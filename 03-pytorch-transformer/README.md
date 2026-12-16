# 03 – Transformer in PyTorch

Goal: my own transformer architecture in PyTorch on the GPU, scaled up to GPT-2 small (124M).

## Scope
- Port my own architecture to PyTorch modules (autograd)
- Check the port: same weights give the same outputs as the NumPy version; loaded GPT-2 weights give the same outputs as the reference implementation
- GPT-2 tokenizer and pre-tokenized data pipeline
- bf16 mixed precision, `torch.compile`, fused attention, gradient accumulation
- Evaluation: validation loss and HellaSwag
- Training runs: TinyStories, then GPT-2 small on FineWeb-Edu

## Data
TinyStories, FineWeb-Edu (10B-token sample)

## How to run
TBD

## Results
TBD

## Learnings
TBD