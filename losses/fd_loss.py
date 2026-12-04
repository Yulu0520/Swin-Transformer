"""Symmetric, batch-normalized KL with gradients through both distributions."""
import math
import torch.nn.functional as F


def symmetric_kl(first, second, temperature=4.):
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError('FD temperature must be finite and positive')
    if first.shape != second.shape or first.ndim != 4:
        raise ValueError('FD KL expects matching BCHW features')
    left = F.log_softmax(first.float().mean((2, 3)) / temperature, dim=1)
    right = F.log_softmax(second.float().mean((2, 3)) / temperature, dim=1)
    return temperature ** 2 * (
        F.kl_div(left, right.exp(), reduction='batchmean') +
        F.kl_div(right, left.exp(), reduction='batchmean'))


def decomposition_losses(normal, low, temperature=4.):
    reconstruction = normal['common'].new_zeros(())
    for features in (normal, low):
        if features['unique'] is not None:
            reconstruction = reconstruction + symmetric_kl(
                features['input'], features['common'] * features['unique'], temperature)
    consistency = symmetric_kl(normal['common'], low['common'], temperature)
    return reconstruction, consistency
