"""Physics-inspired RGB -> camera RAW -> low illumination -> RGB degradation.

Equations/ranges follow hustaia/Feature_Decomposition_Counting (MAET-style
unprocessing). Independently expressed here; clamp final RGB for normalization.
Python, NumPy and Torch RNGs are all seeded by the training loader.
"""
import random
import numpy as np
from scipy.stats import truncnorm
import torch


CAMERAS = (
    ((1.0234, -.2969, -.2266), (-.5625, 1.6328, -.0469), (-.0703, .2188, .6406)),
    ((.4913, -.0541, -.0202), (-.613, 1.3513, .2906), (-.1564, .2151, .7183)),
    ((.838, -.263, -.0639), (-.2887, 1.0725, .2496), (-.0627, .1427, .5438)),
    ((.6596, -.2079, -.0562), (-.4782, 1.3016, .1933), (-.097, .1581, .5181)))
RGB_TO_XYZ = ((.4124564, .3575761, .1804375),
              (.2126729, .7151522, .0721750), (.0193339, .1191920, .9503041))


def degrade_low_light(image):
    if image.ndim != 3 or image.shape[0] != 3 or not torch.isfinite(image).all():
        raise ValueError('Degradation requires finite RGB CHW')
    if image.min() < 0 or image.max() > 1:
        raise ValueError('Degrade RGB before normalization, in [0, 1]')
    pixels = image.float().permute(1, 2, 0)
    gamma = random.uniform(2., 3.5)
    linear = (.5 - torch.asin(1 - 2 * pixels).div(3).sin()).clamp_min(1e-8).pow(gamma)
    matrix = np.asarray(random.choice(CAMERAS)) @ np.asarray(RGB_TO_XYZ)
    # Preserve the reference's column-wise broadcasting of the row sums.
    matrix = matrix / matrix.sum(axis=-1)
    matrix = image.new_tensor(matrix, dtype=torch.float32)
    camera = linear @ matrix.T
    rgb_gain = random.normalvariate(.8, .1)
    red, blue = random.uniform(1.9, 2.4), random.uniform(1.5, 1.9)
    camera = camera * image.new_tensor((rgb_gain / red, rgb_gain, rgb_gain / blue))
    darkness = float(truncnorm.rvs((.01 - .1) / .08, (.1 - .1) / .08, loc=.1, scale=.08))
    camera = camera * darkness
    log_shot = np.random.uniform(np.log(.0001), np.log(.0012))
    shot = np.exp(log_shot)
    read = np.exp(2.18 * log_shot + 1.20 + np.random.normal(scale=.026))
    camera = camera + torch.randn_like(camera) * (camera * shot + read).clamp_min(1e-8).sqrt()
    step = 1 / (255 * random.choice((12, 14, 16)))
    camera = camera + torch.empty_like(camera).uniform_(-step, step)
    balanced = camera * image.new_tensor((red, 1., blue))
    rgb = (balanced @ torch.linalg.inv(matrix).T).clamp_min(1e-8).pow(1 / gamma)
    output = rgb.permute(2, 0, 1).clamp(0, 1).contiguous()
    if not torch.isfinite(output).all():
        raise ValueError('Non-finite degraded RGB')
    return output
