import unittest
import torch
from models.feature_decomposition import CBAM, FeatureDecomposition


class DecompositionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_shapes_independent_parameters_and_counts(self):
        module = FeatureDecomposition()
        self.assertEqual(sum(p.numel() for p in module.common.parameters()), 32866)
        self.assertEqual(sum(p.numel() for p in module.unique.parameters()), 32866)
        self.assertEqual(sum(p.numel() for p in module.parameters()), 65732)
        self.assertFalse({p.data_ptr() for p in module.common.parameters()} &
                         {p.data_ptr() for p in module.unique.parameters()})
        for batch in (1, 3):
            features = torch.randn(batch, 512, 3, 5)
            common, unique = module(features, reconstruction=True)
            self.assertEqual(common.shape, features.shape)
            self.assertEqual(unique.shape, features.shape)
        self.assertIsNone(module(features)[1])

    def test_common_only_has_no_unique_parameters(self):
        module = FeatureDecomposition(common_only=True)
        self.assertEqual(sum(p.numel() for p in module.parameters()), 32866)
        self.assertIsNone(module(torch.randn(1, 512, 2, 2), reconstruction=True)[1])

    def test_invalid_configuration(self):
        for ratio, kernel in ((0, 7), (513, 7), (16, 5)):
            with self.assertRaises(ValueError):
                CBAM(reduction_ratio=ratio, kernel_size=kernel)
