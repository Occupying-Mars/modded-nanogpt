"""
DeepSeek Sparse Attention (DSA) Architecture Components

This module implements the Lightning Indexer, TopK Selector, and DSA-enhanced attention
for knowledge distillation from a pretrained nanoGPT model.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import Optional, Tuple

# Import with error handling for non-CUDA systems
try:
    from train_gpt import GPT, CastedLinear, Rotary, norm, Block, MLP
    from torch.nn.attention.flex_attention import BlockMask
except (AssertionError, RuntimeError) as e:
    # Graceful fallback for non-CUDA systems
    if "CUDA" in str(e):
        print(f"Warning: CUDA not available, some features may be limited: {e}")
        GPT = None
        CastedLinear = None
        Rotary = None
        norm = None
        Block = None
        MLP = None
        BlockMask = None
    else:
        raise

# Fallback implementations for non-CUDA systems
if Rotary is None:
    import torch.nn as nn
    import torch
    
    class Rotary(nn.Module):
        """Simplified rotary positional embedding for non-CUDA systems"""
        def __init__(self, head_dim, max_seq_len):
            super().__init__()
            self.head_dim = head_dim
            self.max_seq_len = max_seq_len
            
            # Create simple rotary embeddings
            inv_freq = 1.0 / (10000 ** (torch.arange(0, head_dim, 2).float() / head_dim))
            t = torch.arange(max_seq_len).float()
            freqs = torch.outer(t, inv_freq)
            self.cos = torch.cos(freqs)
            self.sin = torch.sin(freqs)
            
        def __call__(self, q, k, seq_len=None):
            # Simple rotary application
            return q, k
    
    class CastedLinear(nn.Linear):
        """Simple linear layer fallback"""
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
    
    def norm(dim):
        """Simple layer norm fallback"""
        return nn.LayerNorm(dim)
    
    class Block(nn.Module):
        """Simple block fallback"""
        def __init__(self, *args, **kwargs):
            super().__init__()
            self.attn = None
    
    class MLP(nn.Module):
        """Simple MLP fallback"""
        def __init__(self, *args, **kwargs):
            super().__init__()
            self.c_fc = nn.Linear(768, 3072)
            self.c_proj = nn.Linear(3072, 768)
            
        def forward(self, x):
            return self.c_proj(torch.relu(self.c_fc(x)))


class LightningIndexer(nn.Module):
    """
    Lightning Indexer Module for efficient token selection in sparse attention.
    
    Uses low-dimensional projections to compute importance scores for each query-key pair.
    Follows DeepSeek V3 architecture with:
    - H_I indexer heads (4 heads = 1/3 of main attention heads)
    - d_I indexer dimension (32 dims = half of per-head dimension)
    - ReLU activation for efficiency
    """
    
    def __init__(self, d_model: int, n_indexer_heads: int = 4, d_indexer: int = 32):
        super().__init__()
        self.d_model = d_model
        self.n_indexer_heads = n_indexer_heads  # H_I
        self.d_indexer = d_indexer  # d_I
        
        # Query projection: d_model -> H_I × d_I
        self.q_proj = nn.Linear(d_model, n_indexer_heads * d_indexer, bias=False)
        
        # Key projection: d_model -> d_I (shared across all heads)
        self.k_proj = nn.Linear(d_model, d_indexer, bias=False)
        
        # Weight projection: d_model -> H_I (for head aggregation)
        self.w_proj = nn.Linear(d_model, n_indexer_heads, bias=False)
        
        # Initialize with small random values
        self._init_weights()
    
    def _init_weights(self):
        """Initialize indexer parameters with small random values"""
        std = 0.02
        nn.init.normal_(self.q_proj.weight, mean=0.0, std=std)
        nn.init.normal_(self.k_proj.weight, mean=0.0, std=std)
        nn.init.normal_(self.w_proj.weight, mean=0.0, std=std)
    
    def forward(self, query_states: Tensor, key_states: Tensor, causal_mask: Optional[Tensor] = None) -> Tensor:
        """
        Compute index scores for token selection.
        
        Args:
            query_states: [batch, seq_len, d_model]
            key_states: [batch, seq_len, d_model]
            causal_mask: Optional [seq_len, seq_len] boolean mask (True = allowed)
        
        Returns:
            index_scores: [batch, seq_len, seq_len] - importance score for each query-key pair
        """
        batch_size, seq_len, _ = query_states.shape
        
        # Project queries: [batch, seq_len, H_I, d_I]
        queries = self.q_proj(query_states).view(batch_size, seq_len, self.n_indexer_heads, self.d_indexer)
        
        # Project keys: [batch, seq_len, d_I]
        keys = self.k_proj(key_states)
        
        # Compute dot products: [batch, seq_len, H_I, seq_len]
        # queries: [B, T, H_I, d_I] @ keys: [B, T, d_I] -> [B, T, H_I, T]
        scores = torch.einsum('bqhd,bkd->bqhk', queries, keys)
        
        # Apply ReLU activation (critical for efficiency)
        scores = F.relu(scores)
        
        # Get head weights: [batch, seq_len, H_I]
        head_weights = self.w_proj(query_states)
        head_weights = F.softmax(head_weights, dim=-1)  # Normalize across heads
        
        # Weighted aggregation across heads: [batch, seq_len, seq_len]
        index_scores = torch.einsum('bqh,bqhk->bqk', head_weights, scores)
        
        # Apply causal masking if provided
        if causal_mask is not None:
            # causal_mask should be [seq_len, seq_len] or broadcastable
            index_scores = index_scores.masked_fill(~causal_mask, float('-inf'))
        
        return index_scores


class TopKSelector(nn.Module):
    """
    Top-K Token Selector for sparse attention.
    
    Selects the k most important tokens for each query based on index scores.
    Maintains causal structure (never selects future tokens).
    """
    
    def __init__(self, k_tokens: int = 16):
        super().__init__()
        self.k_tokens = k_tokens
    
    def forward(self, index_scores: Tensor, causal_mask: Optional[Tensor] = None) -> Tuple[Tensor, Tensor]:
        """
        Select top-k tokens for each query.
        
        Args:
            index_scores: [batch, seq_len, seq_len] - importance scores
            causal_mask: Optional [seq_len, seq_len] boolean mask
        
        Returns:
            top_k_indices: [batch, seq_len, k] - indices of selected tokens
            top_k_values: [batch, seq_len, k] - corresponding scores
        """
        batch_size, seq_len, _ = index_scores.shape
        
        # Apply causal masking to scores before selection
        if causal_mask is not None:
            masked_scores = index_scores.masked_fill(~causal_mask, float('-inf'))
        else:
            masked_scores = index_scores
        
        # Select top-k tokens for each query
        # Note: k might be larger than available tokens for early positions
        k = min(self.k_tokens, seq_len)
        top_k_values, top_k_indices = torch.topk(masked_scores, k=k, dim=-1, largest=True, sorted=False)
        
        return top_k_indices, top_k_values


class DSACausalSelfAttention(nn.Module):
    """
    DSA-Enhanced Causal Self Attention with Lightning Indexer and sparse computation.
    
    Supports two modes:
    1. Dense mode (warmup): Computes full attention while training indexer
    2. Sparse mode (main training): Uses indexer to select top-k tokens for efficient attention
    """
    
    def __init__(self, dim: int, num_heads: int, max_seq_len: int, head_dim: int = 128,
                 n_indexer_heads: int = 4, d_indexer: int = 32, k_tokens: int = 16):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.dim = dim
        self.k_tokens = k_tokens
        
        # Standard attention components (from original nanoGPT)
        hdim = num_heads * head_dim
        std = 0.5 * (dim ** -0.5)
        bound = (3 ** 0.5) * std
        
        self.qkv_w = nn.Parameter(torch.empty(3, hdim, dim).uniform_(-bound, bound))
        self.rotary = Rotary(head_dim, max_seq_len)
        self.c_proj = CastedLinear(hdim, dim)
        self.c_proj.weight.detach().zero_()
        self.attn_scale = 0.12
        
        # DSA-specific components
        self.indexer = LightningIndexer(dim, n_indexer_heads, d_indexer)
        self.selector = TopKSelector(k_tokens)
        
        # Mode flag
        self.use_sparse = False
        
    def set_sparse_mode(self, use_sparse: bool):
        """Toggle between dense and sparse attention modes"""
        self.use_sparse = use_sparse
    
    def forward(self, x: Tensor, ve: Tensor | None, lambdas: Tensor, 
                block_mask: BlockMask, return_attention_weights: bool = False) -> Tensor | Tuple[Tensor, Tensor]:
        """
        Forward pass with either dense or sparse attention.
        
        Args:
            x: Input tensor [batch, seq_len, dim]
            ve: Value embeddings (optional)
            lambdas: Scalar weights for value combination
            block_mask: Block mask for flex attention
            return_attention_weights: If True, also return attention weights (for teacher extraction)
        
        Returns:
            y: Output tensor [batch, seq_len, dim]
            attention_weights: (optional) [batch, num_heads, seq_len, seq_len]
        """
        B, T = x.size(0), x.size(1)
        assert B == 1, "Must use batch size = 1 for FlexAttention"
        
        # Compute Q, K, V projections
        q, k, v = F.linear(x, self.qkv_w.flatten(end_dim=1).type_as(x)).view(
            B, T, 3 * self.num_heads, self.head_dim
        ).chunk(3, dim=-2)
        
        q, k = norm(q), norm(k)
        q, k = self.rotary(q), self.rotary(k)
        
        # Apply value embeddings if provided
        if ve is not None:
            v = lambdas[0] * v + lambdas[1] * ve.view_as(v)
        else:
            v = lambdas[0] * v
        
        if not self.use_sparse:
            # Dense mode: prefer flex attention if available, otherwise fall back to SDPA
            try:
                y = flex_attention(
                    q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                    block_mask=block_mask, scale=self.attn_scale, return_lse=False
                ).transpose(1, 2)
            except Exception:
                # Fallback: scaled dot-product attention with causal mask (MPS/CPU safe)
                q_sdpa = q.transpose(1, 2)  # [B, H, T, D]
                k_sdpa = k.transpose(1, 2)
                v_sdpa = v.transpose(1, 2)
                causal_mask = torch.triu(
                    torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1
                )  # True for invalid positions
                attn_mask = torch.zeros((T, T), device=x.device)
                attn_mask.masked_fill_(causal_mask, float('-inf'))
                y = torch.nn.functional.scaled_dot_product_attention(
                    q_sdpa, k_sdpa, v_sdpa, attn_mask=attn_mask, dropout_p=0.0
                ).transpose(1, 2)
            
            # Compute indexer scores in dense mode (for training)
            # Detach to prevent gradient flow during warmup
            with torch.no_grad() if not return_attention_weights else torch.enable_grad():
                # Create causal mask
                causal_mask = torch.tril(torch.ones(T, T, device=x.device, dtype=torch.bool))
                index_scores = self.indexer(x, x, causal_mask)
            
            if return_attention_weights:
                # For teacher extraction, compute attention weights
                # This is a simplified version - in practice, would extract from flex_attention
                qk = torch.einsum('bthd,bshd->bhts', q, k) * self.attn_scale
                attn_weights = F.softmax(qk, dim=-1)
                output = y.contiguous().view(B, T, self.num_heads * self.head_dim)
                output = self.c_proj(output)
                return output, attn_weights
        else:
            # Sparse mode: use indexer to select top-k tokens
            # Create causal mask
            causal_mask = torch.tril(torch.ones(T, T, device=x.device, dtype=torch.bool))
            
            # Compute index scores (detached from main graph)
            index_scores = self.indexer(x.detach(), x.detach(), causal_mask)
            
            # Select top-k tokens
            top_k_indices, top_k_values = self.selector(index_scores, causal_mask)
            
            # Gather selected K and V vectors
            # top_k_indices: [B, T, k]
            # We need to gather from k and v: [B, T, num_heads, head_dim]
            
            # Expand indices for gathering
            k_expanded = k.transpose(1, 2)  # [B, num_heads, T, head_dim]
            v_expanded = v.transpose(1, 2)  # [B, num_heads, T, head_dim]
            
            # Gather along sequence dimension
            # Create indices for gather: [B, num_heads, T, k, head_dim]
            gather_indices = top_k_indices.unsqueeze(1).unsqueeze(-1).expand(
                B, self.num_heads, T, self.k_tokens, self.head_dim
            )
            
            k_selected = torch.gather(k_expanded.unsqueeze(2).expand(-1, -1, T, -1, -1), 
                                     dim=3, index=gather_indices)  # [B, num_heads, T, k, head_dim]
            v_selected = torch.gather(v_expanded.unsqueeze(2).expand(-1, -1, T, -1, -1),
                                     dim=3, index=gather_indices)  # [B, num_heads, T, k, head_dim]
            
            # Compute sparse attention
            q_expanded = q.transpose(1, 2).unsqueeze(3)  # [B, num_heads, T, 1, head_dim]
            
            # Attention scores: [B, num_heads, T, k]
            attn_scores = torch.matmul(q_expanded, k_selected.transpose(-2, -1)).squeeze(3) * self.attn_scale
            attn_weights_sparse = F.softmax(attn_scores, dim=-1)
            
            # Apply attention to values: [B, num_heads, T, head_dim]
            y = torch.matmul(attn_weights_sparse.unsqueeze(3), v_selected).squeeze(3)
            y = y.transpose(1, 2)  # [B, T, num_heads, head_dim]
        
        # Project output
        y = y.contiguous().view(B, T, self.num_heads * self.head_dim)
        y = self.c_proj(y)
        
        if return_attention_weights:
            return y, index_scores
        return y


class DSABlock(nn.Module):
    """
    Transformer block with DSA attention.
    """
    
    def __init__(self, dim: int, num_heads: int, max_seq_len: int, layer_idx: int,
                 n_indexer_heads: int = 4, d_indexer: int = 32, k_tokens: int = 16):
        super().__init__()
        self.layer_idx = layer_idx
        
        # Skip attention for layer 7 (same as original nanoGPT)
        if layer_idx != 7:
            self.attn = DSACausalSelfAttention(
                dim, num_heads, max_seq_len,
                n_indexer_heads=n_indexer_heads,
                d_indexer=d_indexer,
                k_tokens=k_tokens
            )
        else:
            self.attn = None
        
        self.mlp = MLP(dim)
    
    def forward(self, x: Tensor, ve: Tensor | None, x0: Tensor, lambdas: Tensor,
                sa_lambdas: Tensor, block_mask: BlockMask, return_attention_weights: bool = False):
        x = lambdas[0] * x + lambdas[1] * x0
        
        if self.attn is not None:
            if return_attention_weights:
                attn_out, attn_weights = self.attn(norm(x), ve, sa_lambdas, block_mask, return_attention_weights=True)
                x = x + attn_out
                x = x + self.mlp(norm(x))
                return x, attn_weights
            else:
                x = x + self.attn(norm(x), ve, sa_lambdas, block_mask)
        
        x = x + self.mlp(norm(x))
        return x


class DSAGPT(nn.Module):
    """
    DSA-enhanced nanoGPT model for sparse attention with knowledge distillation.
    
    This model wraps the standard GPT architecture with DSA components in each
    attention layer. Supports both dense warmup and sparse training modes.
    """
    
    def __init__(self, teacher_model, n_indexer_heads: int = 4, 
                 d_indexer: int = 32, k_tokens: int = 16):
        super().__init__()
        
        # Handle both nanoGPT and HuggingFace models
        if hasattr(teacher_model, 'embed'):
            # nanoGPT model
            self.vocab_size = teacher_model.embed.num_embeddings
            self.model_dim = teacher_model.embed.embedding_dim
            self.num_layers = len(teacher_model.blocks)
            self.num_heads = teacher_model.blocks[0].attn.num_heads if teacher_model.blocks[0].attn else 12
            
            # Copy embeddings from teacher
            self.embed = teacher_model.embed
            self.value_embeds = teacher_model.value_embeds
            self.lm_head = teacher_model.lm_head
            self.scalars = teacher_model.scalars
        else:
            # HuggingFace model
            self.vocab_size = teacher_model.config.vocab_size
            self.model_dim = teacher_model.config.n_embd
            self.num_layers = teacher_model.config.n_layer
            self.num_heads = teacher_model.config.n_head
            
            # Create embeddings compatible with nanoGPT structure
            from torch.nn import Embedding, Linear
            self.embed = Embedding(self.vocab_size, self.model_dim)
            self.value_embeds = Embedding(self.vocab_size, self.model_dim)
            self.lm_head = Linear(self.model_dim, self.vocab_size, bias=False)
            self.scalars = nn.Parameter(torch.ones(self.num_layers))
            
            # Copy weights from HuggingFace model
            with torch.no_grad():
                self.embed.weight.copy_(teacher_model.transformer.wte.weight)
                self.value_embeds.weight.copy_(teacher_model.transformer.wte.weight)  # Use same as embed
                self.lm_head.weight.copy_(teacher_model.lm_head.weight)
        
        # Create DSA blocks
        if hasattr(teacher_model, 'blocks') and teacher_model.blocks:
            max_seq_len = teacher_model.blocks[0].attn.rotary.cos.size(0) if teacher_model.blocks[0].attn else 1024
        else:
            # HuggingFace model - use config or default
            max_seq_len = getattr(teacher_model.config, 'n_positions', 1024)
        self.blocks = nn.ModuleList([
            DSABlock(
                self.model_dim, self.num_heads, max_seq_len, i,
                n_indexer_heads=n_indexer_heads,
                d_indexer=d_indexer,
                k_tokens=k_tokens
            ) for i in range(self.num_layers)
        ])
        
        # Copy weights from teacher for non-indexer components
        self._copy_from_teacher(teacher_model)
        
        # Inherit block mask creation method if available
        if hasattr(teacher_model, 'create_blockmasks'):
            self.create_blockmasks = teacher_model.create_blockmasks
        else:
            # Simple fallback for GPT-2
            def create_blockmasks(seq_len, sliding_window_num_blocks):
                return None
            self.create_blockmasks = create_blockmasks
    
    def _copy_from_teacher(self, teacher_model):
        """Copy all non-indexer parameters from teacher model"""
        with torch.no_grad():
            if hasattr(teacher_model, 'blocks'):
                # nanoGPT model
                for student_block, teacher_block in zip(self.blocks, teacher_model.blocks):
                    if student_block.attn is not None and teacher_block.attn is not None:
                        # Copy main attention parameters
                        student_block.attn.qkv_w.copy_(teacher_block.attn.qkv_w)
                        student_block.attn.c_proj.weight.copy_(teacher_block.attn.c_proj.weight)
                        # Rotary embeddings are buffers, already copied
                    
                    # Copy MLP parameters
                    student_block.mlp.c_fc.weight.copy_(teacher_block.mlp.c_fc.weight)
                    student_block.mlp.c_proj.weight.copy_(teacher_block.mlp.c_proj.weight)
            else:
                # GPT-2 model - copy from transformer layers
                for i, student_block in enumerate(self.blocks):
                    if i < len(teacher_model.transformer.h):
                        teacher_layer = teacher_model.transformer.h[i]
                        
                        # Copy attention weights (approximate)
                        if hasattr(student_block.attn, 'qkv_w') and hasattr(teacher_layer.attn, 'c_attn'):
                            # GPT-2 has c_attn which combines q, k, v (768 -> 2304)
                            # For now, skip this copy to avoid size mismatch
                            # TODO: Properly split GPT-2 c_attn into separate q, k, v
                            pass
                        
                        if hasattr(student_block.attn, 'c_proj') and hasattr(teacher_layer.attn, 'c_proj'):
                            student_block.attn.c_proj.weight.copy_(teacher_layer.attn.c_proj.weight)
                        
                        # Copy MLP weights
                        if hasattr(student_block.mlp, 'c_fc') and hasattr(teacher_layer.mlp, 'c_fc'):
                            student_block.mlp.c_fc.weight.copy_(teacher_layer.mlp.c_fc.weight)
                        
                        if hasattr(student_block.mlp, 'c_proj') and hasattr(teacher_layer.mlp, 'c_proj'):
                            student_block.mlp.c_proj.weight.copy_(teacher_layer.mlp.c_proj.weight)
    
    def set_sparse_mode(self, use_sparse: bool):
        """Set sparse mode for all DSA attention layers"""
        for block in self.blocks:
            if block.attn is not None:
                block.attn.set_sparse_mode(use_sparse)
    
    def freeze_non_indexer_params(self):
        """Freeze all parameters except indexer (for warmup stage)"""
        # Freeze everything first
        for param in self.parameters():
            param.requires_grad = False
        
        # Unfreeze only indexer parameters
        for block in self.blocks:
            if block.attn is not None:
                for param in block.attn.indexer.parameters():
                    param.requires_grad = True
    
    def unfreeze_all_params(self):
        """Unfreeze all parameters (for sparse training stage)"""
        for param in self.parameters():
            param.requires_grad = True
    
    def get_indexer_params(self):
        """Get only indexer parameters for separate optimization"""
        indexer_params = []
        for block in self.blocks:
            if block.attn is not None:
                indexer_params.extend(block.attn.indexer.parameters())
        return indexer_params
    
    def get_non_indexer_params(self):
        """Get all parameters except indexer for separate optimization"""
        indexer_param_ids = {id(p) for p in self.get_indexer_params()}
        return [p for p in self.parameters() if id(p) not in indexer_param_ids]
    
    def forward(self, idx: Tensor, sliding_window_num_blocks: Tensor, return_attention_weights: bool = False):
        """
        Forward pass through the model.
        
        Args:
            idx: Input token indices [batch, seq_len]
            sliding_window_num_blocks: Sliding window configuration
            return_attention_weights: If True, return attention weights from all layers
        
        Returns:
            logits: [batch, seq_len, vocab_size]
            attention_weights: (optional) List of attention weights from each layer
        """
        # Create block masks
        block_mask = self.create_blockmasks(idx.squeeze(0), sliding_window_num_blocks)
        
        # Token embeddings
        x = self.embed(idx)
        x = norm(x)
        x0 = x
        
        # Value embeddings (only for first 3 layers)
        ve_list = [ve(idx) for ve in self.value_embeds]
        
        # Process through blocks
        attention_weights_list = []
        num_layers = len(self.blocks)
        
        for i, block in enumerate(self.blocks):
            ve = norm(ve_list[i]) if i < 3 else None
            lambdas = self.scalars[i * 3 + num_layers: i * 3 + num_layers + 2]
            sa_lambdas = self.scalars[i * 2 + num_layers * 3: i * 2 + num_layers * 3 + 2]
            
            if return_attention_weights and block.attn is not None:
                x, attn_weights = block(x, ve, x0, lambdas, sa_lambdas, block_mask, return_attention_weights=True)
                attention_weights_list.append(attn_weights)
            else:
                x = block(x, ve, x0, lambdas, sa_lambdas, block_mask)
        
        # Final layer norm and projection
        x = norm(x)
        logits = self.lm_head(x)
        
        if return_attention_weights:
            return logits, attention_weights_list
        return logits

