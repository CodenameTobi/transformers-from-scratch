# transformers-from-scratch

Learning project: from a single neuron to a GPT-style transformer with hand-written backprop, then on to a transformer policy for robots.

## Stages

1. **01-warmup-mlp** – Logistic regression → MLP with LayerNorm in NumPy, manual backprop, trained on MNIST.
2. **02-numpy-transformer** – Small GPT-style transformer in NumPy (CPU) with hand-written backprop, trained on Tiny Shakespeare.
3. **03-pytorch-transformer** – Own architecture in PyTorch (GPU), scaled from TinyStories to GPT-2 small (124M) on FineWeb-Edu.
4. **04-robot-policy** – ACT-style imitation-learning policy based on my own transformer, trained on LeRobot or simulation data, running on a Jetson Orin Nano.

## Rules
Rules to follow during implementation:
- Derive every gradient on paper first.
- Every layer must pass a numerical gradient check.
- Overfit a tiny batch before every full training run.

### AI usage
This project is for learning, so:
- No code in this repo is written by AI, not even a single line.
- AI may be used to explain concepts and give hints.
- Search the web before asking AI for a hint.
- Exception: syntax questions ("How do I create a NumPy array of this shape?", "How do I implement this operation?") may be asked once the underlying operation is fully understood. The answer stays in the chat; I write the actual code myself.
- Copying from non-AI sources (documentation, tutorials, forums) is allowed, e.g. code for downloading MNIST or PyTorch operations.
- AI assistance happens in a separate chat by default. No AI inline autocomplete (e.g. Copilot) in the editor.
- Claude Code is read-only in this repo (writing files and shell access are denied in `.claude/settings.json`) and is only used for debugging hints when stuck.