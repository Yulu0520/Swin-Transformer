from pathlib import Path
import tempfile
import csv
import unittest
from unittest.mock import patch
import numpy as np
from PIL import Image
import torch
from torch import nn

from train import parse_args, run_stage, seed_everything
from models.swin_c_multibatch import SwinTransMultiBatch
from utils.finetune_trainer import load_training_checkpoint
from utils.fd_trainer import paired_objective


class ChannelsLast(nn.Module):
    def forward(self, image):
        return image.permute(0, 2, 3, 1)


class TinyEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Linear(512, 512)

    def forward(self, tokens, shape):
        output = self.projection(tokens)
        return output, [output.permute(1, 0, 2)]


class TinyFDModel(SwinTransMultiBatch):
    def __init__(self):
        nn.Module.__init__(self)
        self.fd, self.fd_mode, self.fd_trained = None, 'off', False
        self.adapter_route = 'dora1'
        self.backbone_features = nn.Sequential(nn.AvgPool2d(16), ChannelsLast())
        self.backbone_norm = nn.Identity()
        self.feature_adapter = nn.Conv2d(3, 512, 1)
        self.encoder = TinyEncoder()
        self.reg_layer_0 = nn.Conv2d(512, 1, 1)
        self.reg_layer_0.bias.data.fill_(2.)

    def set_adapter_route(self, route):
        self.adapter_route = route


def tiny_builder(args, path):
    checkpoint = load_training_checkpoint(path)
    model = TinyFDModel()
    if checkpoint.get('fd'):
        model.attach_fd(**checkpoint['fd']['config'])
        model.fd_trained = checkpoint['fd']['trained']
        model.fd_mode = getattr(args, 'fd_mode', None) or checkpoint['fd']['mode']
    model.load_state_dict(checkpoint['model_state_dict'])
    return model


class FDTrainerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def fixture(self, root):
        for domain in ('day', 'night', 'mix'):
            for split in ('train', 'val'):
                directory = root / domain / split
                directory.mkdir(parents=True)
                for index, name in enumerate(('IMG_1', 'night_IMG_2')):
                    Image.new('RGB', (40, 40), (90 + index * 20, 70, 120)).save(directory / (name + '.jpg'))
                    np.save(directory / (name + '.npy'), np.array([[16., 16., 8.]], dtype=np.float32))
        seed_everything(3)
        model = TinyFDModel()
        torch.save(dict(stage='dora1', model_name='swin_t_trans', dora_rank=12, dora_alpha=12.,
                        dora1_rank=8, dora1_alpha=8., model_state_dict=model.state_dict()), root / 'source.pth')

    def args(self, root, name, epochs, extra=()):
        arguments = ['train.py', '--stage', 'fd', '--dora1-checkpoint', str(root / 'source.pth'),
                     '--data-dir', str(root / 'day'), '--fd-night-val-dir', str(root / 'night/val'),
                     '--fd-mixed-val-dir', str(root / 'mix/val'), '--router-mode', 'filename',
                     '--crop-size', '32', '--batch-size', '2', '--num-workers', '0',
                     '--fd-epochs', str(epochs), '--save-dir', str(root / name)]
        with patch('sys.argv', arguments + list(extra)):
            return parse_args()

    @patch('utils.fd_trainer.torch.cuda.is_available', return_value=False)
    @patch('utils.fd_trainer.build_dual_dora_model', side_effect=tiny_builder)
    def test_fd_training_resume_selection_and_fd_finetune(self, builder, cuda):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.fixture(root)
            full = run_stage(self.args(root, 'full', 2), 'fd')
            partial = run_stage(self.args(root, 'partial', 1), 'fd')
            last = Path(partial).parent / 'last_checkpoint.tar'
            run_stage(self.args(root, 'ignored', 2, ('--resume', str(last))), 'fd')
            expected = load_training_checkpoint(Path(full).parent / 'last_checkpoint.tar')
            actual = load_training_checkpoint(last)
            self.assertEqual(expected['ranking'], actual['ranking'])
            for key, value in expected['model_state_dict'].items():
                self.assertTrue(torch.equal(value, actual['model_state_dict'][key]), key)
            source = load_training_checkpoint(root / 'source.pth')['model_state_dict']
            for key, value in source.items():
                if key.startswith(('encoder.', 'reg_layer_0.')):
                    continue
                self.assertTrue(torch.equal(value, actual['model_state_dict'][key]), key)
            for prefix in ('encoder.', 'reg_layer_0.'):
                self.assertTrue(any(not torch.equal(value, actual['model_state_dict'][key])
                                    for key, value in source.items() if key.startswith(prefix)), prefix)
            self.assertEqual(actual['config']['trainable_modules'], ('fd', 'encoder', 'reg_layer_0'))
            self.assertTrue(actual['fd']['trained'])
            for row in actual['ranking']:
                self.assertAlmostEqual(row['score'], row['mae'] + 2 * row['rmse'])
            log = (last.parent / 'train.log').read_text()
            self.assertIn('epoch0_fd_off', log)
            self.assertIn('epoch0_random_fd', log)
            self.assertIn('weighted_rec', log)
            # Exercise the actual inference CLI for FD metadata/default mode and CSV output.
            import test as evaluation
            for mode in ('off', 'night_only', 'all'):
                with patch('sys.argv', ['test.py', '--fd-checkpoint', full,
                                       '--data-root', str(root), '--router-mode', 'filename',
                                       '--num-workers', '0', '--fd-mode', mode,
                                       '--output-csv', str(root / 'metrics.csv'),
                                       '--routing-csv', str(root / 'routes.csv')]), \
                        patch('test.build_dual_dora_model', side_effect=tiny_builder):
                    evaluation.main()
                with open(root / 'metrics.csv') as source_csv:
                    rows = list(csv.DictReader(source_csv))
                self.assertEqual({row['domain'] for row in rows}, {'day', 'night', 'mix'})
                self.assertEqual(len(rows), 3)
            with patch('sys.argv', ['train.py', '--stage', 'finetune', '--fd-checkpoint', full,
                                   '--finetune-train-dir', str(root / 'mix/train'),
                                   '--finetune-val-dir', str(root / 'mix/val'), '--router-mode', 'filename',
                                   '--crop-size', '32', '--batch-size', '2', '--num-workers', '0',
                                   '--finetune-epochs', '1', '--save-dir', str(root / 'fine')]):
                args = parse_args()
            with patch('utils.finetune_trainer.build_dual_dora_model', side_effect=tiny_builder):
                fine = run_stage(args, 'finetune')
            finetuned = load_training_checkpoint(Path(fine).parent / 'last_checkpoint.tar')
            before = load_training_checkpoint(full)
            self.assertEqual(finetuned['fd'], before['fd'])
            for key, value in before['model_state_dict'].items():
                if key.startswith('fd.'):
                    self.assertTrue(torch.equal(value, finetuned['model_state_dict'][key]), key)
            with self.assertRaisesRegex(ValueError, 'fd_lambda_con'):
                run_stage(self.args(root, 'ignored', 2, ('--resume', str(last), '--fd-lambda-con', '0')), 'fd')

    @patch('utils.fd_trainer.torch.cuda.is_available', return_value=False)
    @patch('utils.fd_trainer.build_dual_dora_model', side_effect=tiny_builder)
    def test_existing_night_training_and_resume_detects_night_image_changes(self, builder, cuda):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.fixture(root)
            generated = root / 'generated'
            generated.mkdir()
            for path in (root / 'day/train').glob('*.jpg'):
                with Image.open(path) as image:
                    image.save(generated / ('night_' + path.name))
            options = ('--fd-paired-night-dir', str(generated), '--fd-night-prefix', 'night_')
            with patch('datasets.fd_crowd.degrade_low_light', side_effect=AssertionError('Unexpected degradation')):
                best = run_stage(self.args(root, 'existing', 1, options), 'fd')
            last = Path(best).parent / 'last_checkpoint.tar'
            state = load_training_checkpoint(last)
            self.assertEqual(state['config']['paired_source'], 'existing_night')
            self.assertEqual(len(state['config']['paired_night_manifest']), 2)
            Image.new('RGB', (40, 40), (0, 0, 0)).save(generated / 'night_IMG_1.jpg')
            with self.assertRaisesRegex(ValueError, 'paired_night_manifest'):
                run_stage(self.args(root, 'ignored', 2, options + ('--resume', str(last))), 'fd')

    def test_both_routes_density_only_and_common_only(self):
        from types import SimpleNamespace
        for common_only in (False, True):
            model = TinyFDModel()
            model.attach_fd(common_only=common_only)
            model.enable_fd_training()
            model.fd_train_mode()
            batch = (torch.randn(2, 3, 32, 32), torch.randn(2, 3, 32, 32),
                     [torch.empty(0, 2)] * 2, [torch.empty(0)] * 2, torch.tensor([32., 32.]))
            for routing in ('same_night', 'domain_specific'):
                args = SimpleNamespace(fd_route_mode=routing, count_loss_weight=.005,
                                       fd_temperature=4., fd_lambda_rec=0., fd_lambda_con=0.)
                with patch.object(model, 'set_adapter_route', wraps=model.set_adapter_route) as routes:
                    loss, logs = paired_objective(model, batch, 'cpu', lambda p, s: [None] * 2,
                                                  lambda p, t, d: d.sum( (1, 2, 3)).mean(), args)
                self.assertEqual([call.args[0] for call in routes.call_args_list],
                                 ['dora' if routing == 'same_night' else 'dora1', 'dora1', 'dora', 'dora1'])
                self.assertEqual(model.adapter_route, 'dora1')
                self.assertEqual(logs['weighted_rec'], 0.)
                self.assertEqual(logs['weighted_con'], 0.)
                self.assertAlmostEqual(logs['total'], logs['density'])
                self.assertTrue(torch.isfinite(loss))
