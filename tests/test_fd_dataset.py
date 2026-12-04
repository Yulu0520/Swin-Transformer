from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from PIL import Image
import torch
from torchvision import transforms

from datasets.crowd import Crowd
from datasets.fd_crowd import PairedCrowd, paired_collate
from datasets.low_illumination_degrading import degrade_low_light
from train import seed_everything


class FDDatasetTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_degradation_finite_range_reproducible_and_before_normalize(self):
        for image in (torch.zeros(3, 20, 20), torch.ones(3, 20, 20), torch.rand(3, 20, 20)):
            seed_everything(5)
            first = degrade_low_light(image)
            seed_everything(5)
            second = degrade_low_light(image)
            self.assertTrue(torch.equal(first, second))
            self.assertTrue(torch.isfinite(first).all())
            self.assertGreaterEqual(first.min(), 0)
            self.assertLessEqual(first.max(), 1)
        with self.assertRaises(ValueError):
            degrade_low_light(torch.full((3, 4, 4), -1.))

    def test_single_shared_geometry_and_fractional_targets(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            Image.fromarray(np.arange(48 * 48 * 3, dtype=np.uint8).reshape(48, 48, 3)).save(path / 'IMG_1.jpg')
            np.save(path / 'IMG_1.npy', np.array([[3., 3., 12.], [20., 20., 8.]], dtype=np.float32))
            paired = PairedCrowd(root, 32, 16)
            original = Crowd(root, 32, 16)
            original.trans = transforms.ToTensor()
            seed_everything(9)
            expected, points, targets, size = original[0]
            seed_everything(9)
            with patch('datasets.fd_crowd.degrade_low_light', side_effect=lambda rgb: rgb.clone()) as degrade:
                normal, low, actual_points, actual_targets, actual_size = paired[0]
            torch.testing.assert_close(degrade.call_args.args[0], expected, rtol=0, atol=0)
            torch.testing.assert_close(normal, paired.normalize(expected), rtol=0, atol=0)
            self.assertTrue(torch.equal(normal, low))
            self.assertTrue(torch.equal(points, actual_points))
            self.assertTrue(torch.equal(targets, actual_targets))
            self.assertEqual(size, actual_size)
            batch = paired_collate([paired[0], paired[0]])
            self.assertEqual(batch[0].shape, (2, 3, 32, 32))
            self.assertEqual(batch[1].shape, batch[0].shape)

    def test_existing_night_pairs_share_every_spatial_augmentation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            day, night = root / 'day', root / 'night'
            day.mkdir()
            night.mkdir()
            pixels = np.arange(48 * 48 * 3, dtype=np.uint8).reshape(48, 48, 3)
            Image.fromarray(pixels).save(day / 'IMG_1.jpg')
            Image.fromarray(pixels // 3).save(night / 'night_IMG_1.jpg')
            for annotations in (np.array([[3., 3., 12.], [20., 20., 8.]], dtype=np.float32),
                                np.empty((0, 3), dtype=np.float32)):
                np.save(day / 'IMG_1.npy', annotations)
                paired = PairedCrowd(str(day), 32, 16, night_root=str(night))
                original = Crowd(str(day), 32, 16)
                original.trans = transforms.ToTensor()
                for seed in range(10):
                    seed_everything(seed)
                    with Image.open(day / 'IMG_1.jpg') as image:
                        expected, points, targets, size = original.train_transform(image.convert('RGB'), annotations.copy())
                    seed_everything(seed)
                    with Image.open(night / 'night_IMG_1.jpg') as image:
                        expected_low, _, _, _ = original.train_transform(image.convert('RGB'), annotations.copy())
                    seed_everything(seed)
                    with patch('datasets.fd_crowd.degrade_low_light', side_effect=AssertionError('Unexpected degradation')):
                        normal, low, actual_points, actual_targets, actual_size = paired[0]
                    torch.testing.assert_close(normal, paired.normalize(expected), rtol=0, atol=0)
                    torch.testing.assert_close(low, paired.normalize(expected_low), rtol=0, atol=0)
                    self.assertTrue(torch.equal(points, actual_points))
                    self.assertTrue(torch.equal(targets, actual_targets))
                    self.assertEqual(size, actual_size)

    def test_existing_pairs_reject_missing_and_different_size_and_support_same_names(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            day, night = root / 'day', root / 'night'
            day.mkdir()
            night.mkdir()
            Image.new('RGB', (40, 40)).save(day / 'IMG_1.jpg')
            np.save(day / 'IMG_1.npy', np.empty((0, 3), dtype=np.float32))
            with self.assertRaisesRegex(FileNotFoundError, 'Missing FD night pair'):
                PairedCrowd(str(day), 32, 16, night_root=str(night))
            Image.new('RGB', (48, 40)).save(night / 'night_IMG_1.jpg')
            with self.assertRaisesRegex(ValueError, 'dimension mismatch'):
                PairedCrowd(str(day), 32, 16, night_root=str(night))
            Image.new('RGB', (40, 40)).save(night / 'IMG_1.jpg')
            paired = PairedCrowd(str(day), 32, 16, night_root=str(night), night_prefix='')
            self.assertEqual(paired[0][0].shape, (3, 32, 32))
            with self.assertRaisesRegex(ValueError, 'same files'):
                PairedCrowd(str(day), 32, 16, night_root=str(day), night_prefix='')
