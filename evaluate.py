"""
Evaluation and Benchmarking for DSA Models

Compares teacher and student models on various metrics:
- Perplexity
- Efficiency (FLOPs, memory, speed)
- Token selection quality
- Text generation quality
"""

import os
import time
import math
import argparse
from pathlib import Path
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor
import numpy as np

from train_gpt import GPT
from model_dsa import DSAGPT
from utils_attention import (
    extract_teacher_attention_manual,
    aggregate_teacher_attention,
    compute_top_k_alignment,
    visualize_attention_patterns
)
from config_dsa import DSAConfig


@dataclass
class EvaluationResults:
    """Results from model evaluation"""
    teacher_perplexity: float
    student_perplexity: float
    perplexity_gap_percent: float
    
    teacher_tokens_per_sec: float
    student_tokens_per_sec: float
    speedup_factor: float
    
    teacher_memory_mb: float
    student_memory_mb: float
    memory_reduction_percent: float
    
    top_k_alignment_percent: float
    avg_unique_tokens_selected: float


class DSAEvaluator:
    """
    Comprehensive evaluator for DSA models.
    """
    
    def __init__(self, teacher_model: GPT, student_model: DSAGPT, config: DSAConfig, device: str = "cuda"):
        self.teacher_model = teacher_model.to(device).eval()
        self.student_model = student_model.to(device).eval()
        self.config = config
        self.device = torch.device(device)
    
    @torch.no_grad()
    def evaluate_perplexity(self, data_loader, max_batches: int = 100) -> tuple[float, float]:
        """
        Evaluate perplexity for both teacher and student models.
        
        Returns:
            teacher_ppl, student_ppl
        """
        print("\nEvaluating perplexity...")
        
        teacher_total_loss = 0.0
        student_total_loss = 0.0
        num_batches = 0
        
        for batch_idx, batch in enumerate(data_loader):
            if batch_idx >= max_batches:
                break
            
            input_ids = batch['input_ids'].to(self.device)
            targets = batch['targets'].to(self.device)
            sliding_window = batch.get('sliding_window_num_blocks', torch.tensor([4], device=self.device))
            
            # Teacher forward pass
            teacher_logits = self.teacher_model(input_ids, sliding_window)
            teacher_loss = F.cross_entropy(
                teacher_logits.view(-1, teacher_logits.size(-1)),
                targets.view(-1),
                ignore_index=-1
            )
            
            # Student forward pass
            student_logits = self.student_model(input_ids, sliding_window)
            student_loss = F.cross_entropy(
                student_logits.view(-1, student_logits.size(-1)),
                targets.view(-1),
                ignore_index=-1
            )
            
            teacher_total_loss += teacher_loss.item()
            student_total_loss += student_loss.item()
            num_batches += 1
        
        teacher_ppl = math.exp(teacher_total_loss / num_batches)
        student_ppl = math.exp(student_total_loss / num_batches)
        
        print(f"Teacher perplexity: {teacher_ppl:.4f}")
        print(f"Student perplexity: {student_ppl:.4f}")
        print(f"Gap: {((student_ppl - teacher_ppl) / teacher_ppl * 100):.2f}%")
        
        return teacher_ppl, student_ppl
    
    @torch.no_grad()
    def evaluate_speed(self, context_length: int = 1024, num_runs: int = 50) -> tuple[float, float]:
        """
        Measure inference speed for both models.
        
        Returns:
            teacher_tokens_per_sec, student_tokens_per_sec
        """
        print(f"\nEvaluating speed (context length: {context_length})...")
        
        # Create dummy input
        input_ids = torch.randint(0, self.config.vocab_size, (1, context_length), device=self.device)
        sliding_window = torch.tensor([4], device=self.device)
        
        # Warmup
        for _ in range(5):
            _ = self.teacher_model(input_ids, sliding_window)
            _ = self.student_model(input_ids, sliding_window)
        
        # Teacher timing
        torch.cuda.synchronize()
        start = time.time()
        for _ in range(num_runs):
            _ = self.teacher_model(input_ids, sliding_window)
        torch.cuda.synchronize()
        teacher_time = (time.time() - start) / num_runs
        
        # Student timing
        torch.cuda.synchronize()
        start = time.time()
        for _ in range(num_runs):
            _ = self.student_model(input_ids, sliding_window)
        torch.cuda.synchronize()
        student_time = (time.time() - start) / num_runs
        
        teacher_tps = context_length / teacher_time
        student_tps = context_length / student_time
        
        print(f"Teacher: {teacher_tps:.2f} tokens/sec ({teacher_time*1000:.2f} ms)")
        print(f"Student: {student_tps:.2f} tokens/sec ({student_time*1000:.2f} ms)")
        print(f"Speedup: {student_tps/teacher_tps:.2f}x")
        
        return teacher_tps, student_tps
    
    @torch.no_grad()
    def evaluate_memory(self, context_length: int = 1024) -> tuple[float, float]:
        """
        Measure memory usage for both models.
        
        Returns:
            teacher_memory_mb, student_memory_mb
        """
        print(f"\nEvaluating memory usage (context length: {context_length})...")
        
        input_ids = torch.randint(0, self.config.vocab_size, (1, context_length), device=self.device)
        sliding_window = torch.tensor([4], device=self.device)
        
        # Teacher memory
        torch.cuda.reset_peak_memory_stats()
        _ = self.teacher_model(input_ids, sliding_window)
        teacher_memory = torch.cuda.max_memory_allocated() / (1024 ** 2)  # MB
        
        # Student memory
        torch.cuda.reset_peak_memory_stats()
        _ = self.student_model(input_ids, sliding_window)
        student_memory = torch.cuda.max_memory_allocated() / (1024 ** 2)  # MB
        
        print(f"Teacher memory: {teacher_memory:.2f} MB")
        print(f"Student memory: {student_memory:.2f} MB")
        print(f"Reduction: {((teacher_memory - student_memory) / teacher_memory * 100):.2f}%")
        
        return teacher_memory, student_memory
    
    @torch.no_grad()
    def evaluate_token_selection(self, data_loader, max_batches: int = 20) -> tuple[float, float]:
        """
        Evaluate token selection quality.
        
        Returns:
            alignment_percent, avg_unique_tokens
        """
        print("\nEvaluating token selection quality...")
        
        total_alignment = 0.0
        total_unique_tokens = 0.0
        num_batches = 0
        
        for batch_idx, batch in enumerate(data_loader):
            if batch_idx >= max_batches:
                break
            
            input_ids = batch['input_ids'].to(self.device)
            sliding_window = batch.get('sliding_window_num_blocks', torch.tensor([4], device=self.device))
            
            # Get teacher attention
            teacher_attn_list = extract_teacher_attention_manual(self.teacher_model, input_ids, sliding_window)
            teacher_target = aggregate_teacher_attention(teacher_attn_list)
            
            # Get student selections
            seq_len = input_ids.size(1)
            causal_mask = torch.tril(torch.ones(seq_len, seq_len, device=self.device, dtype=torch.bool))
            
            # Get indexer scores from first layer (representative)
            block = self.student_model.blocks[0]
            if block.attn is not None:
                x = self.student_model.embed(input_ids)
                from train_gpt import norm
                x = norm(x)
                
                indexer_scores = block.attn.indexer(x, x, causal_mask)
                top_k_indices, _ = block.attn.selector(indexer_scores, causal_mask)
                
                # Compute alignment
                alignment = compute_top_k_alignment(teacher_target, top_k_indices, self.config.k_tokens)
                total_alignment += alignment
                
                # Compute unique tokens selected
                unique_ratio = len(torch.unique(top_k_indices)) / top_k_indices.numel()
                total_unique_tokens += unique_ratio * 100
                
                num_batches += 1
        
        avg_alignment = total_alignment / max(num_batches, 1)
        avg_unique = total_unique_tokens / max(num_batches, 1)
        
        print(f"Top-k alignment with teacher: {avg_alignment:.2f}%")
        print(f"Unique tokens selected: {avg_unique:.2f}%")
        
        return avg_alignment, avg_unique
    
    def generate_comparison(self, prompt: str, max_length: int = 100, temperature: float = 0.8):
        """
        Generate text from both models for comparison.
        
        Args:
            prompt: Input prompt text
            max_length: Maximum generation length
            temperature: Sampling temperature
        """
        print(f"\nGenerating text comparison...")
        print(f"Prompt: {prompt}")
        print("-" * 80)
        
        # This is a placeholder - implement actual generation logic
        # Would need tokenizer and generation loop
        print("Teacher output: [Text generation not implemented]")
        print("Student output: [Text generation not implemented]")
    
    def comprehensive_evaluation(self, data_loader) -> EvaluationResults:
        """
        Run comprehensive evaluation and return results.
        """
        print("\n" + "="*80)
        print("COMPREHENSIVE DSA MODEL EVALUATION")
        print("="*80)
        
        # Perplexity
        teacher_ppl, student_ppl = self.evaluate_perplexity(data_loader)
        ppl_gap = ((student_ppl - teacher_ppl) / teacher_ppl) * 100
        
        # Speed
        teacher_tps, student_tps = self.evaluate_speed(self.config.context_length)
        speedup = student_tps / teacher_tps
        
        # Memory
        teacher_mem, student_mem = self.evaluate_memory(self.config.context_length)
        mem_reduction = ((teacher_mem - student_mem) / teacher_mem) * 100
        
        # Token selection
        alignment, unique_tokens = self.evaluate_token_selection(data_loader)
        
        results = EvaluationResults(
            teacher_perplexity=teacher_ppl,
            student_perplexity=student_ppl,
            perplexity_gap_percent=ppl_gap,
            teacher_tokens_per_sec=teacher_tps,
            student_tokens_per_sec=student_tps,
            speedup_factor=speedup,
            teacher_memory_mb=teacher_mem,
            student_memory_mb=student_mem,
            memory_reduction_percent=mem_reduction,
            top_k_alignment_percent=alignment,
            avg_unique_tokens_selected=unique_tokens
        )
        
        # Print summary
        print("\n" + "="*80)
        print("EVALUATION SUMMARY")
        print("="*80)
        print(f"Perplexity:")
        print(f"  Teacher: {results.teacher_perplexity:.4f}")
        print(f"  Student: {results.student_perplexity:.4f}")
        print(f"  Gap: {results.perplexity_gap_percent:+.2f}%")
        print(f"\nSpeed:")
        print(f"  Teacher: {results.teacher_tokens_per_sec:.2f} tokens/sec")
        print(f"  Student: {results.student_tokens_per_sec:.2f} tokens/sec")
        print(f"  Speedup: {results.speedup_factor:.2f}x")
        print(f"\nMemory:")
        print(f"  Teacher: {results.teacher_memory_mb:.2f} MB")
        print(f"  Student: {results.student_memory_mb:.2f} MB")
        print(f"  Reduction: {results.memory_reduction_percent:.2f}%")
        print(f"\nToken Selection:")
        print(f"  Alignment: {results.top_k_alignment_percent:.2f}%")
        print(f"  Unique tokens: {results.avg_unique_tokens_selected:.2f}%")
        print("="*80)
        
        return results


def main():
    """Main evaluation function"""
    parser = argparse.ArgumentParser(description='Evaluate DSA model')
    parser.add_argument('--teacher-checkpoint', type=str, required=True, help='Path to teacher checkpoint')
    parser.add_argument('--student-checkpoint', type=str, required=True, help='Path to student checkpoint')
    parser.add_argument('--output-dir', type=str, default='./eval_results', help='Output directory for results')
    parser.add_argument('--context-length', type=int, default=1024, help='Context length for evaluation')
    parser.add_argument('--max-batches', type=int, default=100, help='Maximum batches for perplexity eval')
    
    args = parser.parse_args()
    
    # Create output directory
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    
    # Load config
    from config_dsa import get_default_config
    config = get_default_config()
    config.context_length = args.context_length
    
    # Load teacher model
    print(f"Loading teacher model from {args.teacher_checkpoint}")
    teacher_model = GPT(
        vocab_size=config.vocab_size,
        num_layers=config.num_layers,
        num_heads=config.num_heads,
        model_dim=config.model_dim,
        max_seq_len=config.max_seq_len
    )
    teacher_checkpoint = torch.load(args.teacher_checkpoint)
    teacher_model.load_state_dict(teacher_checkpoint['model'])
    
    # Load student model
    print(f"Loading student model from {args.student_checkpoint}")
    student_checkpoint = torch.load(args.student_checkpoint)
    student_model = DSAGPT(
        teacher_model=teacher_model,
        n_indexer_heads=config.n_indexer_heads,
        d_indexer=config.d_indexer,
        k_tokens=config.k_tokens
    )
    student_model.load_state_dict(student_checkpoint['student_model_state'])
    student_model.set_sparse_mode(True)  # Use sparse mode for evaluation
    
    # Create dataloader
    from train_dsa import create_simple_dataloader
    data_loader = create_simple_dataloader(config, 'val')
    
    # Create evaluator
    evaluator = DSAEvaluator(teacher_model, student_model, config)
    
    # Run evaluation
    results = evaluator.comprehensive_evaluation(data_loader)
    
    # Save results
    results_path = Path(args.output_dir) / 'evaluation_results.txt'
    with open(results_path, 'w') as f:
        f.write("DSA Model Evaluation Results\n")
        f.write("="*80 + "\n\n")
        f.write(f"Teacher checkpoint: {args.teacher_checkpoint}\n")
        f.write(f"Student checkpoint: {args.student_checkpoint}\n")
        f.write(f"Context length: {args.context_length}\n")
        f.write(f"K tokens: {config.k_tokens}\n\n")
        f.write(f"Perplexity:\n")
        f.write(f"  Teacher: {results.teacher_perplexity:.4f}\n")
        f.write(f"  Student: {results.student_perplexity:.4f}\n")
        f.write(f"  Gap: {results.perplexity_gap_percent:+.2f}%\n\n")
        f.write(f"Speed:\n")
        f.write(f"  Teacher: {results.teacher_tokens_per_sec:.2f} tokens/sec\n")
        f.write(f"  Student: {results.student_tokens_per_sec:.2f} tokens/sec\n")
        f.write(f"  Speedup: {results.speedup_factor:.2f}x\n\n")
        f.write(f"Memory:\n")
        f.write(f"  Teacher: {results.teacher_memory_mb:.2f} MB\n")
        f.write(f"  Student: {results.student_memory_mb:.2f} MB\n")
        f.write(f"  Reduction: {results.memory_reduction_percent:.2f}%\n\n")
        f.write(f"Token Selection:\n")
        f.write(f"  Alignment: {results.top_k_alignment_percent:.2f}%\n")
        f.write(f"  Unique tokens: {results.avg_unique_tokens_selected:.2f}%\n")
    
    print(f"\nResults saved to {results_path}")


if __name__ == "__main__":
    main()

