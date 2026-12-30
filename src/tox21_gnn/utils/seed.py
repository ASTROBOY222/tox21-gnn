import random
import numpy as np
import torch
import os

def seed_everything(seed=42):
    """
    Sets the seed for reproducibility across multiple libraries.
    Args:
        seed (int): The seed value to use.
    """
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)

    # PyTorch seed settings
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # Optimization for deterministic behavior (optional, but good practice)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False