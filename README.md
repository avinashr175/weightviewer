# weightviewer

A tool for inspecting the internals of open source models from Hugging Face — explore weights, layers, tensors, and architecture, and trace how data flows through a model.

## What it does

- Load any open source model from the Hugging Face Hub
- Inspect model architecture: layers, attention heads, embedding dimensions, parameter counts
- Browse individual tensors and weight matrices by name and shape
- Trace a forward pass to see how activations transform at each layer
- Understand how data flows from input tokens through to output logits

## Use cases

- Learning how transformer architectures work from the inside
- Comparing weight distributions across models or checkpoints
- Debugging model behavior by examining intermediate activations
- Auditing model structure before fine-tuning or deployment

## Getting started

```bash
# clone the repo
git clone https://github.com/your-username/weightviewer.git
cd weightviewer

# install dependencies
pip install -r requirements.txt

# load a model and explore
python main.py --model gpt2
```

## Planned features

- [ ] Interactive layer browser (TUI or web UI)
- [ ] Activation visualization across layers
- [ ] Attention pattern heatmaps
- [ ] Weight statistics (mean, std, sparsity) per tensor
- [ ] Side-by-side model comparison
- [ ] Support for GGUF / safetensors formats
