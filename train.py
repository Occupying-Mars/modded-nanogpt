"""
DSA Training Script

Implements both Stage 1 (Dense Warmup) and Stage 2 (Sparse Training) for DeepSeek Sparse Attention.
"""

import os
import sys
import time
import math
from pathlib import Path
from dataclasses import asdict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
import torch.distributed as dist

# Import nanoGPT components with CUDA fallback
try:
    from train_gpt import GPT
except (AssertionError, RuntimeError) as e:
    if "CUDA" in str(e):
        print(f"Warning: CUDA not available, using HuggingFace model directly: {e}")
        # For non-CUDA systems, we'll handle the teacher model differently
        GPT = None
    else:
        raise

# Import DSA components
from model_dsa import DSAGPT
from utils_attention import (
    extract_teacher_attention_manual,
    aggregate_teacher_attention,
    compute_indexer_kl_loss,
    compute_sparse_indexer_kl_loss,
    compute_top_k_alignment,
    visualize_attention_patterns
)
from config_dsa import DSAConfig, get_default_config, get_test_config

# Optional: wandb for logging
try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
    print("wandb not available, logging to console only")


class DSATrainer:
    """
    Trainer for DSA model with both warmup and sparse training stages.
    """
    
    def __init__(self, config: DSAConfig, teacher_model: GPT, data_loader, val_data_loader=None):
        self.config = config
        self.teacher_model = teacher_model
        self.data_loader = data_loader
        self.val_data_loader = val_data_loader
        
        # Set device - prioritize CUDA, then MPS (Mac Metal), then CPU
        if torch.cuda.is_available():
            self.device = torch.device("cuda")
            print(f"Using CUDA device: {torch.cuda.get_device_name()}")
        elif torch.backends.mps.is_available():
            self.device = torch.device("mps")
            print("Using MPS (Mac Metal) device")
        else:
            self.device = torch.device("cpu")
            print("Using CPU device")
        
        self.dtype = torch.bfloat16 if config.dtype == "bfloat16" else torch.float16
        
        # Create student model with DSA
        print("Creating DSA student model...")
        self.student_model = DSAGPT(
            teacher_model=teacher_model,
            n_indexer_heads=config.n_indexer_heads,
            d_indexer=config.d_indexer,
            k_tokens=config.k_tokens
        ).to(self.device)
        
        # Move teacher to device and set to eval
        self.teacher_model.to(self.device)
        self.teacher_model.eval()
        
        # Training state
        self.global_step = 0
        self.current_stage = None
        
        # Optimizers (will be created per stage)
        self.optimizer = None
        self.indexer_optimizer = None
        self.main_optimizer = None
        
        # Logging
        self.setup_logging()
        
        # Checkpointing
        Path(config.checkpoint_dir).mkdir(parents=True, exist_ok=True)
    
    def setup_logging(self):
        """Setup wandb or console logging"""
        if self.config.wandb_log and WANDB_AVAILABLE:
            wandb.init(
                project=self.config.wandb_project,
                entity="krishnapg2315",
                name=self.config.wandb_run_name,
                config=asdict(self.config),
                tags=["dsa", "sparse-attention", "knowledge-distillation"]
            )
            print(f"Logging to wandb: krishnapg2315/{self.config.wandb_project}")
            
            # Log model architecture summary
            total_params = sum(p.numel() for p in self.student_model.parameters())
            indexer_params = sum(p.numel() for p in self.student_model.get_indexer_params())
            main_params = sum(p.numel() for p in self.student_model.get_non_indexer_params())
            
            wandb.summary.update({
                'model/total_params': total_params,
                'model/indexer_params': indexer_params,
                'model/main_params': main_params,
                'model/indexer_overhead_pct': (indexer_params / total_params * 100),
                'model/num_layers': self.config.num_layers,
                'model/n_indexer_heads': self.config.n_indexer_heads,
                'model/d_indexer': self.config.d_indexer,
                'model/k_tokens': self.config.k_tokens,
                'model/sparsity_pct': (1 - self.config.k_tokens / self.config.context_length) * 100,
            })
        else:
            print("Logging to console only")
    
    def log(self, metrics: dict, step: int = None):
        """Log metrics to wandb or console"""
        step = step if step is not None else self.global_step
        
        if self.config.wandb_log and WANDB_AVAILABLE:
            wandb.log(metrics, step=step)
        
        if step % self.config.log_interval == 0:
            metrics_str = " | ".join([f"{k}: {v:.6f}" if isinstance(v, float) else f"{k}: {v}" 
                                     for k, v in metrics.items()])
            print(f"Step {step} | {metrics_str}")
    
    def save_checkpoint(self, stage: str, step: int, is_best: bool = False):
        """Save model checkpoint"""
        import time
        
        checkpoint = {
            'config': asdict(self.config),
            'student_model_state': self.student_model.state_dict(),
            'global_step': self.global_step,
            'stage': stage,
            'timestamp': time.time(),
            'step': step,
        }
        
        if stage == 'warmup' and self.optimizer is not None:
            checkpoint['optimizer_state'] = self.optimizer.state_dict()
        elif stage == 'sparse':
            if self.indexer_optimizer is not None:
                checkpoint['indexer_optimizer_state'] = self.indexer_optimizer.state_dict()
            if self.main_optimizer is not None:
                checkpoint['main_optimizer_state'] = self.main_optimizer.state_dict()
        
        # Save checkpoint
        save_name = f"checkpoint_{stage}_step{step}.pt"
        if is_best:
            save_name = f"checkpoint_{stage}_best.pt"
        
        save_path = Path(self.config.checkpoint_dir) / save_name
        torch.save(checkpoint, save_path)
        print(f"💾 Saved checkpoint to {save_path}")
        
        # Log checkpoint to wandb
        if self.config.wandb_log and WANDB_AVAILABLE:
            wandb.save(str(save_path))
            wandb.summary[f'checkpoints/{stage}_latest'] = str(save_path)
            if is_best:
                wandb.summary[f'checkpoints/{stage}_best'] = str(save_path)
    
    def load_checkpoint(self, checkpoint_path: str):
        """Load model checkpoint"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.student_model.load_state_dict(checkpoint['student_model_state'])
        self.global_step = checkpoint.get('global_step', 0)
        print(f"Loaded checkpoint from {checkpoint_path}, step {self.global_step}")
        return checkpoint
    
    def stage1_warmup(self):
        """
        Stage 1: Dense Warmup
        
        Train only the indexer to predict teacher attention patterns.
        Main model remains frozen.
        """
        print("\n" + "="*80)
        print("STAGE 1: Dense Warmup - Training Indexer")
        print("="*80)
        
        self.current_stage = 'warmup'
        
        # Freeze non-indexer parameters
        self.student_model.freeze_non_indexer_params()
        self.student_model.set_sparse_mode(False)  # Dense mode
        
        # Create optimizer for indexer only
        indexer_params = self.student_model.get_indexer_params()
        self.optimizer = torch.optim.AdamW(
            indexer_params,
            lr=self.config.warmup_lr,
            weight_decay=self.config.warmup_weight_decay
        )
        
        print(f"Indexer parameters: {sum(p.numel() for p in indexer_params):,}")
        print(f"Training for {self.config.warmup_steps} steps")
        print(f"Batch size: {self.config.warmup_batch_size}")
        print(f"Learning rate: {self.config.warmup_lr}")
        
        # Training loop
        best_kl_loss = float('inf')
        self.student_model.train()
        
        for step in range(self.config.warmup_steps):
            # Get batch
            batch = next(iter(self.data_loader))
            input_ids = batch['input_ids'].to(self.device)
            sliding_window = batch.get('sliding_window_num_blocks', torch.tensor([4], device=self.device))
            
            # Extract teacher attention
            with torch.no_grad():
                teacher_attn_list = extract_teacher_attention_manual(
                    self.teacher_model, input_ids, sliding_window
                )
                teacher_target = aggregate_teacher_attention(teacher_attn_list)
            
            # Forward pass through student (dense mode)
            # Get indexer scores from each layer
            total_kl_loss = 0.0
            num_layers_with_attn = 0
            
            # We need to get indexer scores from each layer
            # For simplicity, let's extract them layer by layer
            with torch.enable_grad():
                # Create causal mask
                seq_len = input_ids.size(1)
                causal_mask = torch.tril(torch.ones(seq_len, seq_len, device=self.device, dtype=torch.bool))
                
                # Get indexer scores from all layers
                # We'll do a forward pass and extract indexer outputs
                block_mask = self.student_model.create_blockmasks(input_ids.squeeze(0), sliding_window)
                x = self.student_model.embed(input_ids)
                from train_gpt import norm
                x = norm(x)
                x0 = x
                ve_list = [ve(input_ids) for ve in self.student_model.value_embeds]
                
                layer_kl_losses = []
                
                for i, block in enumerate(self.student_model.blocks):
                    if block.attn is not None:
                        ve = norm(ve_list[i]) if i < 3 else None
                        lambdas = self.student_model.scalars[i * 3 + self.config.num_layers: 
                                                             i * 3 + self.config.num_layers + 2]
                        sa_lambdas = self.student_model.scalars[i * 2 + self.config.num_layers * 3: 
                                                                i * 2 + self.config.num_layers * 3 + 2]
                        
                        x = lambdas[0] * x + lambdas[1] * x0
                        x_norm = norm(x)
                        
                        # Get indexer scores
                        indexer_scores = block.attn.indexer(x_norm, x_norm, causal_mask)
                        
                        # Compute KL loss with teacher
                        kl_loss = compute_indexer_kl_loss(
                            indexer_scores, teacher_target, causal_mask, reduction='batchmean'
                        )
                        layer_kl_losses.append(kl_loss)
                        
                        # Continue forward pass
                        if ve is not None:
                            attn_out = block.attn(x_norm, ve, sa_lambdas, block_mask)
                        else:
                            attn_out = block.attn(x_norm, None, sa_lambdas, block_mask)
                        x = x + attn_out
                    
                    # MLP
                    x = x + block.mlp(norm(x))
                
                # Average KL loss across layers
                total_kl_loss = torch.stack(layer_kl_losses).mean()
            
            # Backward and optimize
            self.optimizer.zero_grad()
            total_kl_loss.backward()
            
            # Compute gradient norm
            grad_norm = torch.nn.utils.clip_grad_norm_(
                indexer_params, 
                max_norm=float('inf')  # Just compute, don't clip in warmup
            )
            
            self.optimizer.step()
            
            # Logging
            self.global_step += 1
            
            if step % self.config.log_interval == 0:
                # Compute additional metrics
                num_params = sum(p.numel() for p in indexer_params)
                
                metrics = {
                    'warmup/kl_loss': total_kl_loss.item(),
                    'warmup/grad_norm': grad_norm.item(),
                    'warmup/lr': self.optimizer.param_groups[0]['lr'],
                    'warmup/step': step,
                    'warmup/num_indexer_params': num_params,
                }
                
                # Add system metrics
                if self.config.log_system_metrics and torch.cuda.is_available():
                    metrics['system/gpu_memory_allocated_gb'] = torch.cuda.memory_allocated() / 1e9
                    metrics['system/gpu_memory_reserved_gb'] = torch.cuda.memory_reserved() / 1e9
                
                self.log(metrics, step=step)
                
            # Save checkpoint periodically
            if step % 100 == 0 and step > 0:
                self.save_checkpoint('warmup', step, is_best=False)
            
            # Validation
            if step % self.config.warmup_eval_interval == 0 and self.val_data_loader is not None:
                val_kl = self.validate_warmup()
                self.log({'warmup/val_kl_loss': val_kl}, step=step)
                
                if val_kl < best_kl_loss:
                    best_kl_loss = val_kl
                    self.save_checkpoint('warmup', step, is_best=True)
        
        # Save final warmup checkpoint
        self.save_checkpoint('warmup', self.config.warmup_steps, is_best=False)
        print(f"\nWarmup complete! Best KL loss: {best_kl_loss:.6f}")
    
    def validate_warmup(self) -> float:
        """Validate warmup stage"""
        self.student_model.eval()
        total_kl = 0.0
        num_batches = 0
        
        with torch.no_grad():
            for batch in self.val_data_loader:
                if num_batches >= self.config.eval_max_steps:
                    break
                
                input_ids = batch['input_ids'].to(self.device)
                sliding_window = batch.get('sliding_window_num_blocks', torch.tensor([4], device=self.device))
                
                # Get teacher attention
                teacher_attn_list = extract_teacher_attention_manual(
                    self.teacher_model, input_ids, sliding_window
                )
                teacher_target = aggregate_teacher_attention(teacher_attn_list)
                
                # Get indexer scores
                seq_len = input_ids.size(1)
                causal_mask = torch.tril(torch.ones(seq_len, seq_len, device=self.device, dtype=torch.bool))
                
                block_mask = self.student_model.create_blockmasks(input_ids.squeeze(0), sliding_window)
                x = self.student_model.embed(input_ids)
                from train_gpt import norm
                x = norm(x)
                x0 = x
                ve_list = [ve(input_ids) for ve in self.student_model.value_embeds]
                
                layer_kl_losses = []
                
                for i, block in enumerate(self.student_model.blocks):
                    if block.attn is not None:
                        ve = norm(ve_list[i]) if i < 3 else None
                        lambdas = self.student_model.scalars[i * 3 + self.config.num_layers: 
                                                             i * 3 + self.config.num_layers + 2]
                        
                        x = lambdas[0] * x + lambdas[1] * x0
                        x_norm = norm(x)
                        
                        indexer_scores = block.attn.indexer(x_norm, x_norm, causal_mask)
                        kl_loss = compute_indexer_kl_loss(
                            indexer_scores, teacher_target, causal_mask, reduction='batchmean'
                        )
                        layer_kl_losses.append(kl_loss)
                        
                        # Continue forward
                        attn_out = block.attn(x_norm, ve, 
                                            self.student_model.scalars[i * 2 + self.config.num_layers * 3: 
                                                                       i * 2 + self.config.num_layers * 3 + 2],
                                            block_mask)
                        x = x + attn_out
                    
                    x = x + block.mlp(norm(x))
                
                total_kl += torch.stack(layer_kl_losses).mean().item()
                num_batches += 1
        
        self.student_model.train()
        return total_kl / max(num_batches, 1)
    
    def stage2_sparse_training(self):
        """
        Stage 2: Sparse Training
        
        Train the full model with sparse attention:
        - Main model optimized with language modeling loss
        - Indexer optimized with KL divergence loss
        - Separate optimizers for dual optimization
        """
        print("\n" + "="*80)
        print("STAGE 2: Sparse Training - Dual Optimization")
        print("="*80)
        
        self.current_stage = 'sparse'
        
        # Unfreeze all parameters
        self.student_model.unfreeze_all_params()
        self.student_model.set_sparse_mode(True)  # Sparse mode
        
        # Create separate optimizers
        indexer_params = self.student_model.get_indexer_params()
        main_params = self.student_model.get_non_indexer_params()
        
        self.indexer_optimizer = torch.optim.AdamW(
            indexer_params,
            lr=self.config.sparse_indexer_lr,
            weight_decay=self.config.sparse_weight_decay
        )
        
        self.main_optimizer = torch.optim.AdamW(
            main_params,
            lr=self.config.sparse_main_lr,
            weight_decay=self.config.sparse_weight_decay
        )
        
        print(f"Indexer parameters: {sum(p.numel() for p in indexer_params):,}")
        print(f"Main model parameters: {sum(p.numel() for p in main_params):,}")
        print(f"Training for {self.config.sparse_steps} steps")
        print(f"Batch size: {self.config.sparse_batch_size}")
        print(f"Main LR: {self.config.sparse_main_lr}, Indexer LR: {self.config.sparse_indexer_lr}")
        
        # Training loop
        best_val_loss = float('inf')
        self.student_model.train()
        
        for step in range(self.config.sparse_steps):
            # LR warmup
            if step < self.config.sparse_warmup_steps:
                lr_mult = (step + 1) / self.config.sparse_warmup_steps
                for param_group in self.main_optimizer.param_groups:
                    param_group['lr'] = self.config.sparse_main_lr * lr_mult
                for param_group in self.indexer_optimizer.param_groups:
                    param_group['lr'] = self.config.sparse_indexer_lr * lr_mult
            
            # Get batch
            batch = next(iter(self.data_loader))
            input_ids = batch['input_ids'].to(self.device)
            targets = batch['targets'].to(self.device)
            sliding_window = batch.get('sliding_window_num_blocks', torch.tensor([4], device=self.device))
            
            # Get teacher attention for indexer training
            with torch.no_grad():
                teacher_attn_list = extract_teacher_attention_manual(
                    self.teacher_model, input_ids, sliding_window
                )
                teacher_target = aggregate_teacher_attention(teacher_attn_list)
            
            # Forward pass (sparse mode)
            logits = self.student_model(input_ids, sliding_window)
            
            # Language modeling loss
            lm_loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-1
            )
            
            # Backward for main model
            self.main_optimizer.zero_grad()
            lm_loss.backward()
            main_grad_norm = torch.nn.utils.clip_grad_norm_(main_params, self.config.sparse_grad_clip)
            self.main_optimizer.step()
            
            # Now compute indexer loss separately
            # Need to do another forward pass to get indexer scores
            with torch.enable_grad():
                seq_len = input_ids.size(1)
                causal_mask = torch.tril(torch.ones(seq_len, seq_len, device=self.device, dtype=torch.bool))
                
                # Forward to get indexer scores and top-k indices
                block_mask = self.student_model.create_blockmasks(input_ids.squeeze(0), sliding_window)
                x = self.student_model.embed(input_ids)
                from train_gpt import norm
                x = norm(x)
                x0 = x
                ve_list = [ve(input_ids) for ve in self.student_model.value_embeds]
                
                indexer_kl_losses = []
                
                for i, block in enumerate(self.student_model.blocks):
                    if block.attn is not None:
                        lambdas = self.student_model.scalars[i * 3 + self.config.num_layers: 
                                                             i * 3 + self.config.num_layers + 2]
                        x = lambdas[0] * x + lambdas[1] * x0
                        x_norm = norm(x)
                        
                        # Get indexer scores (detached from main graph)
                        indexer_scores = block.attn.indexer(x_norm.detach(), x_norm.detach(), causal_mask)
                        
                        # Get top-k indices
                        top_k_indices, _ = block.attn.selector(indexer_scores, causal_mask)
                        
                        # Compute sparse KL loss
                        kl_loss = compute_sparse_indexer_kl_loss(
                            indexer_scores, teacher_target, top_k_indices, causal_mask, reduction='batchmean'
                        )
                        indexer_kl_losses.append(kl_loss)
                        
                        # Continue forward (but don't use for backprop)
                        with torch.no_grad():
                            ve = norm(ve_list[i]) if i < 3 else None
                            sa_lambdas = self.student_model.scalars[i * 2 + self.config.num_layers * 3: 
                                                                    i * 2 + self.config.num_layers * 3 + 2]
                            attn_out = block.attn(x_norm, ve, sa_lambdas, block_mask)
                            x = x + attn_out
                    
                    with torch.no_grad():
                        x = x + block.mlp(norm(x))
                
                total_indexer_loss = torch.stack(indexer_kl_losses).mean()
            
            # Backward for indexer
            self.indexer_optimizer.zero_grad()
            total_indexer_loss.backward()
            indexer_grad_norm = torch.nn.utils.clip_grad_norm_(
                indexer_params, 
                max_norm=float('inf')  # Don't clip indexer grads
            )
            self.indexer_optimizer.step()
            
            # Logging
            self.global_step += 1
            
            if step % self.config.log_interval == 0:
                perplexity = torch.exp(lm_loss).item()
                
                # Compute token selection diversity
                with torch.no_grad():
                    if len(indexer_kl_losses) > 0:
                        # Get one layer's top-k indices for diversity metric
                        block = self.student_model.blocks[0]
                        if block.attn is not None:
                            x_sample = self.student_model.embed(input_ids)
                            from train_gpt import norm
                            x_sample = norm(x_sample)
                            indexer_scores_sample = block.attn.indexer(x_sample, x_sample, causal_mask)
                            top_k_indices_sample, _ = block.attn.selector(indexer_scores_sample, causal_mask)
                            unique_selected = len(torch.unique(top_k_indices_sample))
                            total_selected = top_k_indices_sample.numel()
                            diversity = unique_selected / total_selected
                        else:
                            diversity = 0.0
                    else:
                        diversity = 0.0
                
                metrics = {
                    'sparse/lm_loss': lm_loss.item(),
                    'sparse/perplexity': perplexity,
                    'sparse/indexer_kl_loss': total_indexer_loss.item(),
                    'sparse/main_grad_norm': main_grad_norm.item(),
                    'sparse/indexer_grad_norm': indexer_grad_norm.item(),
                    'sparse/main_lr': self.main_optimizer.param_groups[0]['lr'],
                    'sparse/indexer_lr': self.indexer_optimizer.param_groups[0]['lr'],
                    'sparse/token_diversity': diversity,
                    'sparse/step': step,
                }
                
                # Add system metrics
                if self.config.log_system_metrics and torch.cuda.is_available():
                    metrics['system/gpu_memory_allocated_gb'] = torch.cuda.memory_allocated() / 1e9
                    metrics['system/gpu_memory_reserved_gb'] = torch.cuda.memory_reserved() / 1e9
                    metrics['system/gpu_utilization_pct'] = torch.cuda.utilization() if hasattr(torch.cuda, 'utilization') else 0.0
                
                self.log(metrics, step=self.global_step)
                
            # Save checkpoint periodically
            if step % self.config.sparse_save_interval == 0 and step > 0:
                self.save_checkpoint('sparse', step, is_best=False)
            
            # Validation
            if step % self.config.sparse_eval_interval == 0 and self.val_data_loader is not None:
                val_loss, val_ppl = self.validate_sparse()
                
                # Compute val improvement
                val_improvement = ((best_val_loss - val_loss) / best_val_loss * 100) if best_val_loss < float('inf') else 0.0
                
                self.log({
                    'sparse/val_loss': val_loss,
                    'sparse/val_perplexity': val_ppl,
                    'sparse/val_improvement_pct': val_improvement,
                    'sparse/best_val_loss': min(best_val_loss, val_loss),
                }, step=self.global_step)
                
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    print(f"🎉 New best validation loss: {val_loss:.4f} (ppl: {val_ppl:.2f})")
                    self.save_checkpoint('sparse', step, is_best=True)
            
            # Save checkpoint
            if step % self.config.sparse_save_interval == 0 and step > 0:
                self.save_checkpoint('sparse', step, is_best=False)
        
        print(f"\nSparse training complete! Best validation loss: {best_val_loss:.6f}")
    
    def validate_sparse(self) -> tuple[float, float]:
        """Validate sparse training stage"""
        self.student_model.eval()
        total_loss = 0.0
        num_batches = 0
        
        with torch.no_grad():
            for batch in self.val_data_loader:
                if num_batches >= self.config.eval_max_steps:
                    break
                
                input_ids = batch['input_ids'].to(self.device)
                targets = batch['targets'].to(self.device)
                sliding_window = batch.get('sliding_window_num_blocks', torch.tensor([4], device=self.device))
                
                logits = self.student_model(input_ids, sliding_window)
                loss = F.cross_entropy(
                    logits.view(-1, logits.size(-1)),
                    targets.view(-1),
                    ignore_index=-1
                )
                
                total_loss += loss.item()
                num_batches += 1
        
        self.student_model.train()
        avg_loss = total_loss / max(num_batches, 1)
        perplexity = math.exp(avg_loss)
        return avg_loss, perplexity
    
    def train(self, run_warmup: bool = True, run_sparse: bool = True):
        """Run full training pipeline"""
        import time
        start_time = time.time()
        
        if run_warmup:
            self.stage1_warmup()
        
        if run_sparse:
            self.stage2_sparse_training()
        
        total_time = time.time() - start_time
        
        print("\n" + "="*80)
        print("Training Complete!")
        print("="*80)
        print(f"Total training time: {total_time/3600:.2f} hours")
        print(f"Total steps: {self.global_step}")
        print(f"Checkpoints saved to: {self.config.checkpoint_dir}")
        
        if self.config.wandb_log and WANDB_AVAILABLE:
            # Log final summary
            wandb.summary.update({
                'training/total_time_hours': total_time / 3600,
                'training/total_steps': self.global_step,
                'training/completed': True,
            })
            wandb.finish()


def load_data_shard(file):
    """Load a data shard from .bin file"""
    from pathlib import Path
    file = Path(file)
    header = torch.from_file(str(file), False, 256, dtype=torch.int32)
    assert header[0] == 20240520, "magic number mismatch"
    assert header[1] == 1, "unsupported version"
    num_tokens = int(header[2])
    with file.open("rb", buffering=0) as f:
        tokens = torch.empty(num_tokens, dtype=torch.uint16, pin_memory=True)
        f.seek(256 * 4)
        nbytes = f.readinto(tokens.numpy())
        assert nbytes == 2 * num_tokens, "number of tokens read does not match header"
    return tokens


def create_dataloader(config: DSAConfig, split: str = 'train'):
    """
    Create dataloader for FineWeb dataset.
    Downloads from HuggingFace if not present.
    """
    import glob
    from pathlib import Path
    
    # Check if data exists
    data_pattern = f"data/fineweb10B/fineweb_{split}_*.bin"
    files = sorted(glob.glob(data_pattern))
    
    if not files:
        print(f"\n⚠️  No {split} data found!")
        print("Download FineWeb dataset first:")
        print("  python data/fineweb.py --version 10B")
        print("\nUsing dummy data for now (won't produce good results)...")
        
        # Fallback to dummy data
        class DummyDataset:
            def __iter__(self):
                while True:
                    input_ids = torch.randint(0, config.vocab_size, (1, config.context_length))
                    targets = torch.randint(0, config.vocab_size, (1, config.context_length))
                    yield {
                        'input_ids': input_ids,
                        'targets': targets,
                        'sliding_window_num_blocks': torch.tensor([4])
                    }
        return DummyDataset()
    
    # Real data loader
    class FineWebDataset:
        def __init__(self, files, seq_len):
            self.files = [Path(f) for f in files]
            self.seq_len = seq_len
            self.current_shard = None
            self.pos = 0
            self.file_idx = 0
            
        def __iter__(self):
            while True:
                # Load new shard if needed
                if self.current_shard is None or self.pos + self.seq_len + 1 >= len(self.current_shard):
                    if self.file_idx >= len(self.files):
                        self.file_idx = 0  # Loop back
                    self.current_shard = load_data_shard(self.files[self.file_idx])
                    self.pos = 0
                    self.file_idx += 1
                
                # Get batch
                buf = self.current_shard[self.pos:self.pos + self.seq_len + 1]
                input_ids = buf[:-1].unsqueeze(0).to(dtype=torch.int64)
                targets = buf[1:].unsqueeze(0).to(dtype=torch.int64)
                self.pos += self.seq_len
                
                yield {
                    'input_ids': input_ids,
                    'targets': targets,
                    'sliding_window_num_blocks': torch.tensor([4])
                }
    
    return FineWebDataset(files, config.context_length)


def main():
    """Main training function"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Train DSA model')
    parser.add_argument('--teacher-checkpoint', type=str, help='Path to teacher model checkpoint')
    parser.add_argument('--config', type=str, default='default', choices=['default', 'test'])
    parser.add_argument('--warmup-only', action='store_true', help='Run only warmup stage')
    parser.add_argument('--sparse-only', action='store_true', help='Run only sparse stage')
    parser.add_argument('--resume', type=str, help='Resume from checkpoint')
    
    args = parser.parse_args()
    
    # Get config
    if args.config == 'test':
        config = get_test_config()
    else:
        config = get_default_config()
    
    if args.teacher_checkpoint:
        config.teacher_checkpoint = args.teacher_checkpoint
    
    print("DSA Training Configuration:")
    print("="*80)
    for key, value in asdict(config).items():
        print(f"{key:30s}: {value}")
    print("="*80)
    
    # Load or create teacher model
    print("\nInitializing teacher model...")
    
    # Prefer nanoGPT teacher checkpoints; fallback to HuggingFace GPT-2
    if config.teacher_checkpoint:
        print(f"Loading teacher from {config.teacher_checkpoint}")
        checkpoint = torch.load(config.teacher_checkpoint, map_location='cpu')
        teacher_model = None
        # Try nanoGPT first if GPT class is available and checkpoint looks nanoGPT-like
        try:
            if 'model' in checkpoint and 'source' in checkpoint and 'huggingface' in str(checkpoint['source']).lower():
                raise RuntimeError('Checkpoint is HuggingFace-sourced; using HF loader')
            # Build nanoGPT teacher from checkpoint config if present, else from DSA config
            ck_cfg = checkpoint.get('config', {})
            vocab_size = ck_cfg.get('vocab_size', getattr(config, 'vocab_size', 50304))
            num_layers = ck_cfg.get('num_layers', getattr(config, 'num_layers', 12))
            num_heads = ck_cfg.get('num_heads', getattr(config, 'num_heads', 12))
            model_dim = ck_cfg.get('model_dim', getattr(config, 'model_dim', 768))
            max_seq_len = ck_cfg.get('max_seq_len', getattr(config, 'max_seq_len', 1024))
            teacher_model = GPT(
                vocab_size=vocab_size,
                num_layers=num_layers,
                num_heads=num_heads,
                model_dim=model_dim,
                max_seq_len=max_seq_len,
            )
            teacher_model.load_state_dict(checkpoint['model'])
            print("Loaded nanoGPT teacher model")
        except Exception as e:
            # Fallback to HuggingFace GPT-2
            from transformers import GPT2LMHeadModel
            print(f"Falling back to HuggingFace GPT-2 teacher ({e})")
            teacher_model = GPT2LMHeadModel.from_pretrained('gpt2')
            if 'model' in checkpoint:
                try:
                    teacher_model.load_state_dict(checkpoint['model'])
                    print("Loaded checkpoint weights into HuggingFace GPT-2 model")
                except Exception:
                    print("Warning: Using pretrained GPT-2 weights (checkpoint incompatible)")
            else:
                print("Using pretrained GPT-2 weights")
    else:
        # No checkpoint provided: use pretrained GPT-2 as teacher
        from transformers import GPT2LMHeadModel
        teacher_model = GPT2LMHeadModel.from_pretrained('gpt2')
        print("Created HuggingFace GPT-2 model as teacher")
    
    # Create dataloaders
    print("\nCreating dataloaders...")
    train_loader = create_dataloader(config, 'train')
    val_loader = create_dataloader(config, 'val')
    
    # Create trainer
    print("\nInitializing trainer...")
    trainer = DSATrainer(
        config=config,
        teacher_model=teacher_model,
        data_loader=train_loader,
        val_data_loader=val_loader
    )
    
    # Run training
    run_warmup = not args.sparse_only
    run_sparse = not args.warmup_only
    
    trainer.train(run_warmup=run_warmup, run_sparse=run_sparse)


if __name__ == "__main__":
    main()

