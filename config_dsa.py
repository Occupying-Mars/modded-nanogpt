"""
Configuration for DSA Training
"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class DSAConfig:
    """Configuration for DeepSeek Sparse Attention training"""
    
    # Model architecture
    model_dim: int = 768
    num_layers: int = 12
    num_heads: int = 12
    head_dim: int = 128
    vocab_size: int = 50304
    max_seq_len: int = 1024
    
    # DSA-specific architecture
    n_indexer_heads: int = 4  # H_I = 1/3 of main heads
    d_indexer: int = 32  # Half of per-head dimension (64)
    k_tokens: int = 16  # Number of tokens to attend to (1.6% of 1024)
    
    # Dataset
    dataset_name: str = "fineweb"
    context_length: int = 1024
    data_dir: str = "./data"
    
    # Stage 1: Dense Warmup
    warmup_steps: int = 500
    warmup_batch_size: int = 8
    warmup_lr: float = 1e-3
    warmup_weight_decay: float = 0.0
    warmup_eval_interval: int = 50
    
    # Stage 2: Sparse Training
    sparse_steps: int = 5000
    sparse_batch_size: int = 16
    sparse_main_lr: float = 7.3e-6  # For main model parameters
    sparse_indexer_lr: float = 1e-3  # For indexer parameters
    sparse_weight_decay: float = 0.01
    sparse_warmup_steps: int = 100  # LR warmup steps
    sparse_grad_clip: float = 1.0
    sparse_eval_interval: int = 50
    sparse_save_interval: int = 500
    
    # Training
    device: str = "auto"  # auto-detect: cuda -> mps -> cpu
    dtype: str = "bfloat16"  # or "float16"
    compile_model: bool = True
    seed: int = 42
    
    # nanoGPT-style optimizations
    use_flash_attention: bool = True  # Use flash attention if available
    gradient_accumulation_steps: int = 1  # Accumulate gradients
    use_muon: bool = True  # Use muon optimizer (nanoGPT style)
    muon_beta: float = 0.9  # Muon momentum parameter
    learning_rate_decay: bool = True  # Cosine decay
    warmup_ratio: float = 0.1  # Warmup ratio for LR schedule
    
    # Logging
    log_interval: int = 25
    wandb_project: str = "dsa-nanogpt"
    wandb_run_name: Optional[str] = None
    wandb_log: bool = True
    log_system_metrics: bool = True  # Log GPU memory, etc.
    
    # Checkpointing
    checkpoint_dir: str = "./checkpoints"
    teacher_checkpoint: Optional[str] = None
    resume_checkpoint: Optional[str] = None
    
    # Evaluation
    eval_batch_size: int = 8
    eval_max_steps: int = 50
    
    # Progressive training (optional)
    use_progressive_context: bool = False
    progressive_schedule: list = field(default_factory=lambda: [
        (2000, 1024, 16),  # (steps, context_len, k_tokens)
        (2000, 2048, 32),
        (2000, 4096, 65),
    ])
    
    def get_k_for_context(self, context_len: int) -> int:
        """Calculate k_tokens for a given context length (1.6% sparsity)"""
        return max(8, int(context_len * 0.016))
    
    def update_for_context(self, context_len: int):
        """Update config for a specific context length"""
        self.context_length = context_len
        self.k_tokens = self.get_k_for_context(context_len)


# Default configuration
def get_default_config() -> DSAConfig:
    """Get default DSA configuration"""
    return DSAConfig()


# Small config for testing
def get_test_config() -> DSAConfig:
    """Get configuration for quick testing"""
    config = DSAConfig()
    config.warmup_steps = 100
    config.sparse_steps = 500
    config.warmup_batch_size = 4
    config.sparse_batch_size = 4
    config.context_length = 512
    config.k_tokens = 8
    config.eval_max_steps = 10
    return config

