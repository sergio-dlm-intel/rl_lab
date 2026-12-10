import os

# Before any env module imports Genesis: without it quadrants imports pip, after which setuptools' distutils shim
# breaks every later `import torch._dynamo` (e.g. the first torch.optim.Adam).
os.environ.setdefault("QD_MANYLINUX2014_OK", "1")
