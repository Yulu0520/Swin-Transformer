import copy
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import torch
from models.swin_c_multibatch import swin_t_trans
from test import build_dual_dora_model


class FDCheckpointTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_legacy_roundtrip_fd_metadata_and_strict_keys(self):
        model = swin_t_trans(pretrained=False)
        model.enable_dual_dora(2, 2., 3, 3.)
        metadata = dict(model_name='swin_t_trans', stage='dora1', adapter_type='parallel_dora_dora1',
                        dora_rank=2, dora_alpha=2., dora1_rank=3, dora1_alpha=3.)
        args = SimpleNamespace(model_name='swin_t_trans', dual_route='dora1', fd_mode=None)
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'model.pth'
            torch.save(dict(metadata, model_state_dict=model.state_dict()), path)
            restored = build_dual_dora_model(args, path)
            self.assertIsNone(restored.fd)
            self.assertEqual(restored.fd_mode, 'off')
            args.fd_mode = 'night_only'
            with self.assertRaisesRegex(ValueError, 'trained FD'):
                build_dual_dora_model(args, path)
            args.fd_mode = None
            model.attach_fd()
            model.fd_trained = True
            metadata.update(stage='fd', fd=dict(architecture='parallel_cbam_v1', config=model.fd_config,
                                                trained=True, mode='night_only', route_mode='same_night'))
            state = model.state_dict()
            torch.save(dict(metadata, model_state_dict=state), path)
            restored = build_dual_dora_model(args, path)
            self.assertEqual(restored.fd_mode, 'night_only')
            self.assertTrue(restored.fd_trained)
            for key, value in state.items():
                self.assertTrue(torch.equal(value, restored.state_dict()[key]), key)
            # Reuse the restored architecture so invalid-state tests stay inexpensive.
            for missing in ('fd.common.spatial.weight', 'feature_adapter.0.weight'):
                broken = dict(state)
                del broken[missing]
                torch.save(dict(metadata, model_state_dict=broken), path)
                fresh = swin_t_trans(pretrained=False)
                with patch('test.models.swin_t_trans', return_value=fresh):
                    with self.assertRaises(RuntimeError):
                        build_dual_dora_model(args, path)
            broken = dict(state, unrelated=torch.zeros(1))
            torch.save(dict(metadata, model_state_dict=broken), path)
            with self.assertRaises(RuntimeError):
                build_dual_dora_model(args, path)
            bad = copy.deepcopy(metadata)
            bad.pop('fd')
            torch.save(dict(bad, model_state_dict=state), path)
            with self.assertRaisesRegex(ValueError, 'metadata'):
                build_dual_dora_model(args, path)
