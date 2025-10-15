# DeepSeek Sparse Attention for nanoGPT

Sparse attention using knowledge distillation. Reduces attention from O(L²) to O(L×k) with minimal quality loss.

## Quick Start

```bash
# 1. Download FineWeb dataset (10B tokens, ~20GB)
# Option A: Interactive script
./download_data.sh

# Option B: Direct command
python data/fineweb.py --version 10B

# 2. Download teacher model from HuggingFace
uv add transformers
python download_model.py --model gpt2 --output teacher.pt

# 3. Train DSA student
python train.py --teacher-checkpoint teacher.pt

# 4. Evaluate
python evaluate.py \
    --teacher-checkpoint teacher.pt \
    --student-checkpoint checkpoints/checkpoint_sparse_best.pt
```

## Dataset

Uses **FineWeb** from HuggingFace (high-quality web data):
- 10B version: ~20GB, 10 billion tokens
- 100B version: ~200GB, 100 billion tokens

Download automatically tokenizes and saves as .bin files in `data/fineweb10B/`

If you skip this step, training will use dummy random data (won't produce good results).

## What This Does

- **Lightning Indexer**: Learns which tokens are important (4 heads, 32 dims, ~130K params/layer)
- **Top-K Selection**: Only attends to k=16 most important tokens (98.4% sparsity)
- **Two-Stage Training**:
  - Stage 1 (500 steps): Train indexer to match teacher attention
  - Stage 2 (5000 steps): Train full model with sparse attention
- **Knowledge Distillation**: Student learns from teacher's attention patterns

## Results

- Perplexity gap: < 5%
- Speed: 2-4× faster on long contexts
- Memory: 60-100× less for attention
- Parameters: Only +1.2% overhead

## Files

- `model_dsa.py` - Architecture (LightningIndexer, TopKSelector, DSAGPT)
- `utils_attention.py` - Teacher attention extraction
- `config_dsa.py` - Configuration
- `train.py` - Training pipeline
- `evaluate.py` - Evaluation suite
- `download_model.py` - Download from HuggingFace

## Logging & Monitoring

Training automatically logs to **W&B** (entity: `krishnapg2315`):

**Metrics logged**:
- Losses: KL divergence, language modeling, perplexity
- Gradients: Norms for main model and indexer
- Learning rates: Both optimizers
- System: GPU memory, utilization
- Token diversity: Unique tokens selected
- Validation: Loss and perplexity improvements

**View runs**: https://wandb.ai/krishnapg2315/dsa-nanogpt

**Checkpoints**: Saved every 100 steps (warmup) / 500 steps (sparse) + best models uploaded to W&B

## Configuration

Edit `config_dsa.py`:

```python
# DSA settings
n_indexer_heads = 4     # Indexer heads
d_indexer = 32          # Indexer dimension
k_tokens = 16           # Top-k selection (1.6% of 1024)

# Warmup
warmup_steps = 500
warmup_lr = 1e-3

# Sparse training
sparse_steps = 5000
sparse_main_lr = 7.3e-6
sparse_indexer_lr = 1e-3
```

## Advanced

### Train from scratch (instead of HuggingFace)
```bash
python train_gpt.py  # Base nanoGPT training
```

### Custom sparsity
```python
config.k_tokens = 32  # Less sparse
config.k_tokens = 8   # More sparse
```

### Progressive context lengths
```python
config.use_progressive_context = True
```

## Architecture

```
Input → Embedding
  ↓
  Lightning Indexer (predicts important tokens)
  ↓
  Top-K Selector (picks k=16 tokens)
  ↓
  Sparse Attention (only on selected tokens)
  ↓
  Output
```

## Training Details

### Stage 1: Dense Warmup
- Freeze main model
- Train indexer only
- Loss: KL(teacher_attention || indexer_scores)
- 500 steps, lr=1e-3

### Stage 2: Sparse Training
- Unfreeze all
- Dual optimization:
  - Main model: language modeling loss
  - Indexer: KL divergence loss
- 5000 steps, lr=7.3e-6 (main), 1e-3 (indexer)

## Citation

Based on DeepSeek-V3 sparse attention and nanoGPT-speedrun.

## Troubleshooting

**"CUDA not available"**: Needs GPU for training

**"Perplexity explosion"**: Lower `sparse_main_lr` to 5e-6

**"No speedup"**: Test with longer contexts (≥2048 tokens)
