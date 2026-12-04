"""Paired data: reuse exactly one existing spatial transform and target draw."""
from pathlib import Path
from PIL import Image
import numpy as np
from torchvision import transforms
from datasets.crowd import Crowd
from datasets.low_illumination_degrading import degrade_low_light
import torch


class PairedCrowd(Crowd):
    def __init__(self, root_path, crop_size, downsample_ratio, night_root=None, night_prefix='night_'):
        super().__init__(root_path, crop_size, downsample_ratio, False, 'train')
        self.night_paths = None
        self.night_prefix = night_prefix
        if night_root:
            if not Path(night_root).is_dir():
                raise FileNotFoundError('FD paired night directory not found: ' + str(night_root))
            if Path(night_root).resolve() == Path(root_path).resolve() and not night_prefix:
                raise ValueError('Normal/night pairs cannot be the same files')
            self.night_paths = [str(Path(night_root) / (night_prefix + Path(path).name))
                                for path in self.im_list]
            for normal, night in zip(self.im_list, self.night_paths):
                if not Path(night).is_file():
                    raise FileNotFoundError('Missing FD night pair for ' + normal + ': ' + night)
                with Image.open(normal) as left, Image.open(night) as right:
                    if left.size != right.size:
                        raise ValueError('FD pair dimension mismatch: ' + normal + ' / ' + night)
        self.trans = transforms.ToTensor()
        self.normalize = transforms.Normalize([.485, .456, .406], [.229, .224, .225])

    def __getitem__(self, index):
        if self.night_paths is None:
            normal, points, targets, size = super().__getitem__(index)
            low = degrade_low_light(normal)
        else:
            path = Path(self.im_list[index])
            points = np.load(path.with_suffix('.npy'))
            with Image.open(path) as normal_image, Image.open(self.night_paths[index]) as night_image:
                normal, low, points, targets, size = self.train_transform(
                    normal_image.convert('RGB'), points, paired_img=night_image.convert('RGB'))
        return self.normalize(normal), self.normalize(low), points, targets, size


def paired_collate(batch):
    normal, low, points, targets, sizes = zip(*batch)
    return torch.stack(normal), torch.stack(low), points, targets, torch.tensor(sizes).float()
