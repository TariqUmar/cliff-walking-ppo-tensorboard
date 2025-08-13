# Simple library version checker for PPO Cliff Walking project

print("=== Library Versions ===\n")

# Core libraries
import numpy
print(f"numpy: {numpy.__version__}")

import pandas
print(f"pandas: {pandas.__version__}")

import matplotlib
print(f"matplotlib: {matplotlib.__version__}")

import gymnasium
print(f"gymnasium: {gymnasium.__version__}")

import stable_baselines3
print(f"stable-baselines3: {stable_baselines3.__version__}")

import torch
print(f"torch: {torch.__version__}")

# Logging & monitoring
import tensorboard
print(f"tensorboard: {tensorboard.__version__}")

try:
    import tensorboardX
    print(f"tensorboardX: {tensorboardX.__version__}")
except ImportError:
    print("tensorboardX: NOT INSTALLED")

# Optional helpers
try:
    import shimmy
    print(f"shimmy: {shimmy.__version__}")
except ImportError:
    print("shimmy: NOT INSTALLED")

print("\n=== All libraries checked ===")
