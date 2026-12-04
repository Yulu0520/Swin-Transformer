import unittest
from unittest.mock import patch
import torch
from models.swin_c_multibatch import swin_t_trans


class FDRoutingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(17)
        cls.model = swin_t_trans(pretrained=False)
        cls.model.enable_dual_dora(2, 2., 3, 3., active_route='dora1')
        cls.model.attach_fd()
        cls.model.fd_trained = True
        cls.model.eval()
        cls.image = torch.randn(1, 3, 64, 64)

    def test_all_modes_route_common_only_and_restore_overrides(self):
        model = self.model
        for mode in ('off', 'night_only', 'all'):
            for route in ('dora', 'dora1'):
                with patch.object(model.fd.common, 'forward', wraps=model.fd.common.forward) as common, \
                     patch.object(model.fd.unique, 'forward', side_effect=AssertionError('Unique inference')):
                    with torch.inference_mode():
                        output, _ = model(self.image, route=route, fd_mode=mode)
                    expected = mode == 'all' or (mode == 'night_only' and route == 'dora')
                    self.assertEqual(common.call_count, int(expected))
                    self.assertEqual(output.shape, (1, 1, 4, 4))
                    self.assertEqual(model.adapter_route, 'dora1')
                    self.assertEqual(model.fd_mode, 'off')
        with self.assertRaises(ValueError):
            model(self.image, route='dora', fd_mode='bad')
        self.assertEqual(model.adapter_route, 'dora1')
        self.assertTrue(all(m.active_route == 'dora1' for m in model.modules() if hasattr(m, 'active_route')))

    def test_missing_trained_weights_rejected(self):
        model = self.model
        model.fd_trained = False
        try:
            with self.assertRaisesRegex(ValueError, 'trained FD'):
                model(self.image, route='dora', fd_mode='night_only')
            with torch.inference_mode():
                model(self.image, route='dora1', fd_mode='night_only')
        finally:
            model.fd_trained = True
