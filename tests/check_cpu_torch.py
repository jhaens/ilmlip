"""CI check: the environment holds the CPU build of torch and no CUDA wheels."""
import importlib.metadata as md

import torch

assert torch.version.cuda is None, f"CUDA build of torch: {torch.__version__}"
CUDA_DISTS = ("cuda-toolkit", "cuda-bindings", "cuda-pathfinder", "triton")
bad = sorted({d.name for d in md.distributions() if d.name.lower().startswith("nvidia-") or d.name.lower() in CUDA_DISTS})
assert not bad, f"CUDA wheels installed: {bad}"
