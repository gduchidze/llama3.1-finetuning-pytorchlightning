# Llama 3.1 Fine-tuning with PyTorch Lightning

A streamlined implementation for fine-tuning Meta's Llama 3.1 8B model using PyTorch Lightning and LoRA (Low-Rank Adaptation).

## Overview

This repository provides a simple and efficient way to fine-tune the Llama 3.1 8B model using PyTorch Lightning framework. It leverages LoRA for parameter-efficient fine-tuning and includes both a complete fine-tuning example and a toy example for understanding the Lightning workflow.

## Features

- 🚀 **Parameter-Efficient Fine-tuning**: Uses LoRA (Low-Rank Adaptation) to train only a small fraction of model parameters
- ⚡ **PyTorch Lightning Integration**: Built on PyTorch Lightning for clean, scalable training code
- 📊 **Alpaca Dataset**: Pre-configured to use the Alpaca 2k instruction dataset
- 🔧 **Configurable Training**: Easy-to-modify hyperparameters and training configuration
- 💾 **Checkpoint Management**: Automatic checkpoint saving with LoRA weight merging
- 🎯 **Mixed Precision Training**: Supports bfloat16 for faster training on modern GPUs

## Prerequisites

- Python 3.8+
- CUDA-compatible GPU with sufficient VRAM (recommended: 24GB+ for Llama 3.1 8B)
- PyTorch 2.0+
- PyTorch Lightning
- LitGPT library

## Installation

1. Clone the repository:
```bash
git clone https://github.com/gduchidze/llama3.1-finetuning-pytorchlightning.git
cd llama3.1-finetuning-pytorchlightning
```

2. Install required dependencies:
```bash
pip install torch lightning litgpt
```

3. Download the Llama 3.1 8B model checkpoint:
```bash
# Follow LitGPT instructions to download the model
# The model should be placed in: checkpoints/meta-llama/Meta-Llama-3.1-8B/
```

## Usage

### Quick Start with Toy Example

The `train.py` file contains a minimal example demonstrating PyTorch Lightning basics:

```bash
python train.py
```

This toy example shows:
- How to define a Lightning Module
- Basic training loop setup
- Optimizer configuration

### Fine-tuning Llama 3.1

The `test.py` file contains the complete Llama 3.1 fine-tuning implementation:

```bash
python test.py
```

This will:
1. Load the Llama 3.1 8B base model
2. Apply LoRA adapters to query and value projection layers
3. Train on the Alpaca 2k dataset for 2 epochs
4. Save the fine-tuned model with merged LoRA weights

## Configuration

### LoRA Parameters

Modify these in `test.py` to adjust the LoRA configuration:

```python
self.model = GPT.from_name(
    name="Llama-3.1-8B",
    lora_r=32,              # LoRA rank
    lora_alpha=16,          # LoRA alpha scaling factor
    lora_dropout=0.05,      # Dropout probability
    lora_query=True,        # Apply LoRA to query projections
    lora_key=False,         # Apply LoRA to key projections
    lora_value=True,        # Apply LoRA to value projections
)
```

### Training Parameters

Adjust training settings in the `Trainer` configuration:

```python
trainer = L.Trainer(
    devices=1,                      # Number of GPUs
    max_epochs=2,                   # Number of training epochs
    accumulate_grad_batches=8,      # Gradient accumulation steps
    precision="bf16-true",          # Mixed precision training
)
```

### Optimizer Settings

Configure the optimizer and learning rate schedule:

```python
optimizer = torch.optim.AdamW(
    self.model.parameters(),
    lr=0.0002,                # Learning rate
    weight_decay=0.0,         # Weight decay
    betas=(0.9, 0.95)        # Adam beta parameters
)
```

### Data Configuration

Modify dataset parameters in the data setup:

```python
data.connect(
    tokenizer,
    batch_size=1,            # Batch size per device
    max_seq_length=512       # Maximum sequence length
)
```

## Project Structure

```
.
├── train.py          # Toy example demonstrating PyTorch Lightning basics
├── test.py           # Complete Llama 3.1 fine-tuning implementation
└── checkpoints/      # Directory for model checkpoints (not included)
    └── meta-llama/
        └── Meta-Llama-3.1-8B/
            └── lit_model.pth
```

## How It Works

### LitLLM Module

The `LitLLM` class in `test.py` defines the Lightning Module with three key methods:

1. **`__init__`**: Initializes the model with LoRA adapters and marks only LoRA parameters as trainable
2. **`on_train_start`**: Loads the pre-trained Llama 3.1 base weights before training begins
3. **`training_step`**: Computes the loss using chunked cross-entropy for memory efficiency
4. **`configure_optimizers`**: Sets up the AdamW optimizer with learning rate warmup

### Training Flow

1. Dataset is loaded and tokenized using the Alpaca 2k dataset
2. Model is initialized with LoRA adapters (only ~0.1% of parameters are trainable)
3. Base model weights are loaded from checkpoint
4. Training runs with gradient accumulation and mixed precision
5. Final model is saved with LoRA weights merged back into the base model

## Memory Optimization

The implementation includes several memory optimization techniques:

- **LoRA**: Trains only a small fraction of parameters
- **Gradient Accumulation**: Accumulates gradients over 8 batches
- **Mixed Precision**: Uses bfloat16 for reduced memory usage
- **Chunked Cross-Entropy**: Computes loss in chunks to save memory
- **Empty Init**: Uses `empty_init=True` for faster model initialization

## Outputs

After training, the fine-tuned model is saved to:
```
checkpoints/finetuned.ckpt
```

This checkpoint contains the merged LoRA weights and can be loaded for inference.

## Tips for Success

1. **Start Small**: Begin with a smaller model or dataset to verify your setup
2. **Monitor Memory**: Watch GPU memory usage and adjust `batch_size` or `accumulate_grad_batches` accordingly
3. **Experiment with LoRA Rank**: Higher `lora_r` values give more capacity but require more memory
4. **Adjust Learning Rate**: The default 2e-4 works well, but you may need to tune it for your dataset
5. **Use Warmup**: Learning rate warmup helps stabilize training in the early steps

## Troubleshooting

### Out of Memory Error
- Reduce `batch_size` to 1 (it's already at minimum)
- Increase `accumulate_grad_batches` to 16 or 32
- Reduce `max_seq_length` to 256 or 128
- Use a smaller LoRA rank (`lora_r=8` or `lora_r=16`)

### Model Loading Error
- Ensure the checkpoint path is correct: `checkpoints/meta-llama/Meta-Llama-3.1-8B/lit_model.pth`
- Verify you have downloaded the Llama 3.1 8B model using LitGPT's download utilities

### Slow Training
- Verify you're using a CUDA-capable GPU
- Check that `precision="bf16-true"` is enabled
- Ensure gradient accumulation is working (`accumulate_grad_batches=8`)

## License

Please refer to Meta's Llama 3.1 license for terms regarding model usage. This code implementation is provided as-is for educational and research purposes.

## Acknowledgments

- **Meta AI**: For the Llama 3.1 model
- **Lightning AI**: For PyTorch Lightning and LitGPT
- **LoRA Authors**: For the parameter-efficient fine-tuning technique
- **Alpaca Dataset**: For the instruction-following dataset

## Contributing

Contributions are welcome! Feel free to open issues or submit pull requests to improve the implementation.

## References

- [PyTorch Lightning Documentation](https://lightning.ai/docs/pytorch/stable/)
- [LitGPT Repository](https://github.com/Lightning-AI/litgpt)
- [LoRA Paper](https://arxiv.org/abs/2106.09685)
- [Llama 3.1 Model Card](https://ai.meta.com/blog/meta-llama-3-1/)
