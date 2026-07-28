import torch


def causal_mask(size):
    # Upper-triangular (excluding diagonal) = future positions -> must be masked
    mask = torch.triu(torch.ones(1, size, size), diagonal=1).type(torch.int)
    return mask == 0
