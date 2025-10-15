"""
Download pretrained GPT-2 model from HuggingFace and save in compatible format.
"""

import torch
import argparse
from pathlib import Path


def download_gpt2(model_name='gpt2', output_path='teacher.pt'):
    """
    Download GPT-2 from HuggingFace and save in compatible format.
    
    Args:
        model_name: 'gpt2', 'gpt2-medium', 'gpt2-large', or 'gpt2-xl'
        output_path: Where to save the model
    """
    try:
        from transformers import GPT2LMHeadModel, GPT2Config
    except ImportError:
        print("ERROR: transformers not installed")
        print("Install with: uv add transformers")
        return False
    
    print(f"Downloading {model_name} from HuggingFace...")
    
    # Download model and config
    model = GPT2LMHeadModel.from_pretrained(model_name)
    config = model.config
    
    print(f"Model downloaded:")
    print(f"  Layers: {config.n_layer}")
    print(f"  Heads: {config.n_head}")
    print(f"  Dimension: {config.n_embd}")
    print(f"  Vocab size: {config.vocab_size}")
    print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Save checkpoint in simple format
    checkpoint = {
        'model': model.state_dict(),
        'config': {
            'vocab_size': config.vocab_size,
            'num_layers': config.n_layer,
            'num_heads': config.n_head,
            'model_dim': config.n_embd,
            'max_seq_len': config.n_positions,
        },
        'source': f'huggingface:{model_name}',
        'is_gpt2': True,
    }
    
    torch.save(checkpoint, output_path)
    print(f"\n✓ Saved GPT-2 model to {output_path}")
    print(f"\nUse with: python train.py --teacher-checkpoint {output_path}")
    
    return True


def main():
    parser = argparse.ArgumentParser(description='Download GPT-2 model from HuggingFace')
    parser.add_argument('--model', type=str, default='gpt2',
                       choices=['gpt2', 'gpt2-medium', 'gpt2-large', 'gpt2-xl'],
                       help='Which GPT-2 model to download')
    parser.add_argument('--output', type=str, default='teacher.pt',
                       help='Where to save the model')
    
    args = parser.parse_args()
    
    success = download_gpt2(args.model, args.output)
    
    if not success:
        return 1
    
    return 0


if __name__ == '__main__':
    import sys
    sys.exit(main())