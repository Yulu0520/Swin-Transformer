import unittest
import torch
from losses.fd_loss import symmetric_kl, decomposition_losses
from models.feature_decomposition import FeatureDecomposition


class FDLossTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_identity_symmetry_batchmean_and_both_gradients(self):
        first = torch.randn(2, 16, 3, 4, requires_grad=True)
        second = torch.randn_like(first, requires_grad=True)
        self.assertLess(abs(symmetric_kl(first, first).item()), 2e-6)
        value = symmetric_kl(first, second)
        torch.testing.assert_close(value, symmetric_kl(second, first))
        torch.testing.assert_close(value, symmetric_kl(first.repeat(2, 1, 1, 1), second.repeat(2, 1, 1, 1)))
        # Independent probability-space formula also checks kl_div argument order.
        p = (first.mean((2, 3)) / 4).softmax(1)
        q = (second.mean((2, 3)) / 4).softmax(1)
        expected = 16 * ((p * (p.log() - q.log())).sum() +
                         (q * (q.log() - p.log())).sum()) / 2
        torch.testing.assert_close(value, expected, atol=2e-6, rtol=2e-5)
        value.backward()
        for tensor in (first, second):
            self.assertTrue(torch.isfinite(tensor.grad).all())
            self.assertGreater(tensor.grad.abs().sum().item(), 0)

    def test_unique_only_receives_reconstruction_gradients(self):
        module = FeatureDecomposition()
        source = torch.randn(2, 512, 3, 3)
        other = torch.randn_like(source)
        for objective in ('density', 'rec', 'con'):
            module.zero_grad(set_to_none=True)
            common, unique = module(source, reconstruction=True)
            low_common, low_unique = module(other, reconstruction=True)
            rec, con = decomposition_losses(dict(input=source, common=common, unique=unique),
                                           dict(input=other, common=low_common, unique=low_unique))
            loss = dict(density=common.square().mean(), rec=rec, con=con)[objective]
            loss.backward()
            self.assertGreater(sum(p.grad.abs().sum().item() for p in module.common.parameters()), 0)
            if objective == 'rec':
                self.assertGreater(sum(p.grad.abs().sum().item() for p in module.unique.parameters()), 0)
            else:
                self.assertTrue(all(p.grad is None for p in module.unique.parameters()))

    def test_extreme_values_and_temperature_validation(self):
        first = torch.randn(2, 16, 2, 2) * 1000
        self.assertTrue(torch.isfinite(symmetric_kl(first, -first)))
        for temperature in (0, -1, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                symmetric_kl(first, first, temperature)
