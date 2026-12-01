# Copyright (C) 2026 Xiaomi Corporation.

# PyTorch 2.1 must expose the public pytree registration API before any
# indirect Transformers import (Lightning -> torchmetrics -> torchvision ->
# torch.onnx -> Transformers).  Keeping this at package entry also covers
# tests, data-only tools and external callers that do not use tools/train.py.
from mibot.utils.compat import patch_torch_pytree

patch_torch_pytree()
