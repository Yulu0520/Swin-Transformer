import unittest
import torch
from models.swin_c_multibatch import swin_t_trans
from losses.fd_loss import decomposition_losses


class FDTrainingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_joint_decoder_training_preserves_backbone_and_adapter(self):
        torch.manual_seed(11)
        model = swin_t_trans(pretrained=False)
        model.enable_dual_dora(2, 2., 3, 3., active_route='dora1')
        model.eval()
        with torch.no_grad():
            model.reg_layer_0[-1].bias.fill_(2.)
        image = torch.randn(2, 3, 64, 64)
        model.attach_fd()
        model.enable_fd_training()
        model.fd_train_mode()
        self.assertTrue(model.fd.training)
        for module in (model.backbone_features, model.backbone_norm, model.feature_adapter):
            self.assertFalse(module.training)
        for module in (model.encoder, model.reg_layer_0):
            self.assertTrue(module.training)
        prefixes = ('fd.', 'encoder.', 'reg_layer_0.')
        self.assertTrue(all(n.startswith(prefixes) for n, p in model.named_parameters() if p.requires_grad))
        updated = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
        frozen = {n: p.detach().clone() for n, p in model.named_parameters() if not p.requires_grad}
        optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-3)
        density, _, normal = model(image, route='dora', fd_training=True)
        density.sum().backward()
        self.assertGreater(sum(p.grad.abs().sum().item() for p in model.fd.common.parameters()), 0)
        self.assertTrue(all(p.grad is None for p in model.fd.unique.parameters()))
        for module in (model.encoder, model.reg_layer_0):
            self.assertGreater(sum(p.grad.abs().sum().item() for p in module.parameters()
                                   if p.grad is not None), 0)
        optimizer.zero_grad(set_to_none=True)
        density, _, normal = model(image, route='dora', fd_training=True)
        low_density, _, low = model(image * .2, route='dora', fd_training=True)
        rec, con = decomposition_losses(normal, low)
        (density.sum() + low_density.sum() + rec + con).backward()
        optimizer.step()
        for name, parameter in model.named_parameters():
            if name in frozen:
                self.assertIsNone(parameter.grad, name)
                self.assertTrue(torch.equal(parameter, frozen[name]), name)
        for prefix in ('fd.common.', 'fd.unique.', 'encoder.', 'reg_layer_0.'):
            self.assertTrue(any(not torch.equal(p, updated[n]) for n, p in model.named_parameters()
                                if n.startswith(prefix)), prefix)
        self.assertEqual(model.adapter_route, 'dora1')

    def test_finetune_only_shared_modules_and_optional_common(self):
        model = swin_t_trans(pretrained=False)
        model.enable_dual_dora(2, 2., 3, 3.)
        model.attach_fd()
        for unfreeze in (False, True):
            model.enable_finetune(unfreeze_fd=unfreeze)
            model.finetune_train_mode()
            prefixes = ('feature_adapter.', 'encoder.', 'reg_layer_0.') + (('fd.common.',) if unfreeze else ())
            names = [n for n, p in model.named_parameters() if p.requires_grad]
            self.assertTrue(names)
            self.assertTrue(all(n.startswith(prefixes) for n in names))
            self.assertFalse(any(p.requires_grad for p in model.fd.unique.parameters()))
            self.assertEqual(model.fd.common.training, unfreeze)
            self.assertFalse(model.fd.unique.training)
