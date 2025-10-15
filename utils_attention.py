"""
Teacher Attention Extraction Utilities

Functions for extracting and aggregating attention patterns from a teacher model
for knowledge distillation in DSA training.
"""

import torch
import torch.nn.functional as F
from torch import Tensor
from typing import List, Dict
import torch.nn as nn


class AttentionCaptureHook:
    """
    Hook for capturing attention weights during forward pass.
    """
    
    def __init__(self):
        self.attention_weights = []
        self.handles = []
    
    def clear(self):
        """Clear captured attention weights"""
        self.attention_weights = []
    
    def remove_hooks(self):
        """Remove all registered hooks"""
        for handle in self.handles:
            handle.remove()
        self.handles = []
    
    def register_hooks(self, model):
        """
        Register forward hooks on all attention layers.
        
        Note: This is a simplified version. The actual implementation would need to
        hook into the flex_attention mechanism or compute attention weights separately.
        """
        self.remove_hooks()
        self.clear()
        
        # For the nanoGPT architecture with flex_attention, we need a different approach
        # We'll compute attention weights manually
        pass


def extract_teacher_attention_manual(teacher_model, input_ids: Tensor, sliding_window_num_blocks: Tensor) -> List[Tensor]:
    """
    Manually extract attention patterns from teacher model by computing attention weights.
    
    This is necessary because flex_attention doesn't expose attention weights directly.
    We recompute the attention weights in a compatible way.
    
    Args:
        teacher_model: Pretrained teacher GPT model
        input_ids: Input token indices [1, seq_len]
        sliding_window_num_blocks: Sliding window configuration
    
    Returns:
        attention_weights_list: List of [1, num_heads, seq_len, seq_len] tensors,
                               one per layer
    """
    attention_weights_list = []
    
    with torch.no_grad():
        # Create block masks
        block_mask = teacher_model.create_blockmasks(input_ids.squeeze(0), sliding_window_num_blocks)
        
        # Token embeddings
        x = teacher_model.embed(input_ids)
        from train_gpt import norm
        x = norm(x)
        x0 = x
        
        # Value embeddings
        ve_list = [ve(input_ids) for ve in teacher_model.value_embeds]
        
        # Process through blocks and extract attention
        num_layers = len(teacher_model.blocks)
        B, T = input_ids.shape
        
        for i, block in enumerate(teacher_model.blocks):
            ve = norm(ve_list[i]) if i < 3 else None
            lambdas = teacher_model.scalars[i * 3 + num_layers: i * 3 + num_layers + 2]
            sa_lambdas = teacher_model.scalars[i * 2 + num_layers * 3: i * 2 + num_layers * 3 + 2]
            
            # Update x with skip connections
            x = lambdas[0] * x + lambdas[1] * x0
            
            # Extract attention weights if attention layer exists
            if block.attn is not None:
                attn = block.attn
                x_norm = norm(x)
                
                # Compute QKV
                q, k, v = F.linear(x_norm, attn.qkv_w.flatten(end_dim=1).type_as(x_norm)).view(
                    B, T, 3 * attn.num_heads, attn.head_dim
                ).chunk(3, dim=-2)
                
                q, k = norm(q), norm(k)
                q, k = attn.rotary(q), attn.rotary(k)
                
                # Compute attention weights
                # q, k: [B, T, num_heads, head_dim]
                q = q.transpose(1, 2)  # [B, num_heads, T, head_dim]
                k = k.transpose(1, 2)  # [B, num_heads, T, head_dim]
                
                # Attention scores: [B, num_heads, T, T]
                attn_scores = torch.matmul(q, k.transpose(-2, -1)) * attn.attn_scale
                
                # Apply causal mask
                causal_mask = torch.tril(torch.ones(T, T, device=x.device, dtype=torch.bool))
                attn_scores = attn_scores.masked_fill(~causal_mask, float('-inf'))
                
                # Softmax to get attention weights
                attn_weights = F.softmax(attn_scores, dim=-1)
                attention_weights_list.append(attn_weights)
                
                # Continue forward pass
                if ve is not None:
                    v = sa_lambdas[0] * v + sa_lambdas[1] * ve.view_as(v)
                else:
                    v = sa_lambdas[0] * v
                
                v = v.transpose(1, 2)  # [B, num_heads, T, head_dim]
                y = torch.matmul(attn_weights, v).transpose(1, 2)
                y = y.contiguous().view(B, T, attn.num_heads * attn.head_dim)
                y = attn.c_proj(y)
                x = x + y
            
            # MLP
            x = x + block.mlp(norm(x))
    
    return attention_weights_list


def aggregate_teacher_attention(attention_weights_list: List[Tensor]) -> Tensor:
    """
    Aggregate attention weights across all heads and layers.
    
    Following DeepSeek paper:
    1. Sum attention scores across all heads in all layers
    2. Apply L1-normalization along sequence dimension
    
    Args:
        attention_weights_list: List of [batch, num_heads, seq_len, seq_len] tensors
    
    Returns:
        target_distribution: [batch, seq_len, seq_len] - L1-normalized attention distribution
    """
    if not attention_weights_list:
        raise ValueError("No attention weights to aggregate")
    
    # Sum across all layers and heads
    # Each element is [batch, num_heads, seq_len, seq_len]
    total_attention = torch.zeros_like(attention_weights_list[0][:, 0, :, :])  # [batch, seq_len, seq_len]
    
    for attn_weights in attention_weights_list:
        # Sum across heads: [batch, num_heads, seq_len, seq_len] -> [batch, seq_len, seq_len]
        total_attention += attn_weights.sum(dim=1)
    
    # L1-normalize along the sequence dimension (dim=-1)
    # For each query token t, normalize p_target[t, :] so that sum over all keys = 1
    # Using L1 norm as specified in the paper (not L2 or softmax)
    target_distribution = total_attention / (total_attention.sum(dim=-1, keepdim=True) + 1e-10)
    
    return target_distribution


def compute_indexer_kl_loss(indexer_scores: Tensor, teacher_distribution: Tensor,
                            causal_mask: Tensor, reduction: str = 'batchmean') -> Tensor:
    """
    Compute KL divergence loss between indexer predictions and teacher attention.
    
    Args:
        indexer_scores: [batch, seq_len, seq_len] - raw scores from indexer
        teacher_distribution: [batch, seq_len, seq_len] - L1-normalized teacher attention
        causal_mask: [seq_len, seq_len] - boolean causal mask
        reduction: 'batchmean' or 'sum' or 'mean'
    
    Returns:
        kl_loss: Scalar KL divergence loss
    """
    # Apply causal mask to indexer scores
    masked_scores = indexer_scores.masked_fill(~causal_mask, float('-inf'))
    
    # Apply softmax to indexer scores to get predicted distribution
    indexer_distribution = F.softmax(masked_scores, dim=-1)
    
    # Compute KL divergence: KL(teacher || indexer)
    # F.kl_div expects log-probabilities as first argument
    kl_loss = F.kl_div(
        indexer_distribution.log(),
        teacher_distribution,
        reduction=reduction,
        log_target=False
    )
    
    return kl_loss


def compute_sparse_indexer_kl_loss(indexer_scores: Tensor, teacher_distribution: Tensor,
                                   top_k_indices: Tensor, causal_mask: Tensor,
                                   reduction: str = 'batchmean') -> Tensor:
    """
    Compute KL divergence loss for sparse mode, only over selected tokens.
    
    Args:
        indexer_scores: [batch, seq_len, seq_len] - raw scores from indexer
        teacher_distribution: [batch, seq_len, seq_len] - L1-normalized teacher attention
        top_k_indices: [batch, seq_len, k] - indices of selected tokens
        causal_mask: [seq_len, seq_len] - boolean causal mask
        reduction: 'batchmean' or 'sum' or 'mean'
    
    Returns:
        kl_loss: Scalar KL divergence loss
    """
    batch_size, seq_len, k = top_k_indices.shape
    
    # Gather teacher distribution values for selected tokens
    # teacher_distribution: [B, T, T], top_k_indices: [B, T, k]
    teacher_selected = torch.gather(
        teacher_distribution, dim=-1, index=top_k_indices
    )  # [B, T, k]
    
    # Renormalize teacher distribution over selected set
    teacher_selected = teacher_selected / (teacher_selected.sum(dim=-1, keepdim=True) + 1e-10)
    
    # Gather indexer scores for selected tokens
    indexer_selected = torch.gather(
        indexer_scores, dim=-1, index=top_k_indices
    )  # [B, T, k]
    
    # Apply softmax to indexer scores over selected set
    indexer_distribution = F.softmax(indexer_selected, dim=-1)
    
    # Compute KL divergence
    kl_loss = F.kl_div(
        indexer_distribution.log(),
        teacher_selected,
        reduction=reduction,
        log_target=False
    )
    
    return kl_loss


def visualize_attention_patterns(teacher_attn: Tensor, student_indexer_scores: Tensor,
                                 top_k_indices: Tensor, tokenizer=None, tokens=None,
                                 save_path: str = None):
    """
    Visualize teacher attention vs student indexer selections.
    
    Args:
        teacher_attn: [seq_len, seq_len] - aggregated teacher attention
        student_indexer_scores: [seq_len, seq_len] - student indexer scores
        top_k_indices: [seq_len, k] - selected token indices
        tokenizer: Optional tokenizer for displaying tokens
        tokens: Optional token IDs [seq_len]
        save_path: Optional path to save visualization
    """
    try:
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print("Matplotlib not available for visualization")
        return
    
    seq_len = teacher_attn.shape[0]
    teacher_attn_np = teacher_attn.detach().cpu().numpy()
    student_scores_np = F.softmax(student_indexer_scores, dim=-1).detach().cpu().numpy()
    
    # Create selection mask from top_k_indices
    selection_mask = torch.zeros_like(student_indexer_scores)
    for i in range(seq_len):
        selection_mask[i, top_k_indices[i]] = 1.0
    selection_mask_np = selection_mask.detach().cpu().numpy()
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    # Teacher attention
    im1 = axes[0].imshow(teacher_attn_np, cmap='viridis', aspect='auto')
    axes[0].set_title('Teacher Attention (Aggregated)')
    axes[0].set_xlabel('Key Position')
    axes[0].set_ylabel('Query Position')
    plt.colorbar(im1, ax=axes[0])
    
    # Student indexer predictions
    im2 = axes[1].imshow(student_scores_np, cmap='viridis', aspect='auto')
    axes[1].set_title('Student Indexer Scores (Softmax)')
    axes[1].set_xlabel('Key Position')
    axes[1].set_ylabel('Query Position')
    plt.colorbar(im2, ax=axes[1])
    
    # Student selections (sparse)
    im3 = axes[2].imshow(selection_mask_np, cmap='binary', aspect='auto')
    axes[2].set_title('Student Top-K Selections')
    axes[2].set_xlabel('Key Position')
    axes[2].set_ylabel('Query Position')
    plt.colorbar(im3, ax=axes[2])
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved attention visualization to {save_path}")
    else:
        plt.show()
    
    plt.close()


def compute_top_k_alignment(teacher_attn: Tensor, top_k_indices: Tensor, k: int) -> float:
    """
    Compute alignment percentage between teacher's top-k attention and student's selections.
    
    Args:
        teacher_attn: [batch, seq_len, seq_len] - teacher attention weights
        top_k_indices: [batch, seq_len, k] - student's selected token indices
        k: Number of top tokens to compare
    
    Returns:
        alignment_percentage: Percentage of overlap between teacher and student top-k
    """
    batch_size, seq_len, _ = teacher_attn.shape
    
    # Get teacher's top-k indices
    _, teacher_top_k = torch.topk(teacher_attn, k=k, dim=-1, largest=True)
    
    # Compute overlap
    # For each query position, count how many selected tokens match teacher's top-k
    total_overlap = 0
    total_comparisons = batch_size * seq_len * k
    
    for b in range(batch_size):
        for q in range(seq_len):
            teacher_set = set(teacher_top_k[b, q].cpu().tolist())
            student_set = set(top_k_indices[b, q].cpu().tolist())
            overlap = len(teacher_set & student_set)
            total_overlap += overlap
    
    alignment_percentage = (total_overlap / total_comparisons) * 100.0
    return alignment_percentage

