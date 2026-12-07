# utils_expand.py
import torch
import torch.nn as nn
import torch.nn.functional as F

def expand_key_bias(old_key: nn.Parameter,
                    old_bias: nn.Parameter,
                    init_fn,
                    device=None):
    """
    Append 1 row to key:(N,d) / bias:(N,), initialized via init_fn.
    Returns new nn.Parameter.
    """
    N, d = old_key.shape
    device = device or old_key.device
    new_key  = nn.Parameter(torch.zeros(N + 1, d, device=device))
    new_bias = nn.Parameter(torch.zeros(N + 1,     device=device))

    with torch.no_grad():
        new_key[:N].copy_(old_key)
        new_bias[:N].copy_(old_bias)
        init_fn(new_key[N:N+1])
        new_bias[N] = 0.1

    return new_key, new_bias
