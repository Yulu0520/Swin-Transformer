import unittest
from unittest.mock import patch
from train import parse_args, run_pipeline


class FDCLITest(unittest.TestCase):
    def args(self, *options):
        with patch('sys.argv', ['train.py', *options]):
            return parse_args()

    def test_pipeline_keeps_old_four_stages_and_opts_into_five(self):
        for enabled in (False, True):
            options = ['--stage', 'all', '--router-mode', 'filename']
            if enabled:
                options += ['--fd-enabled', '--fd-night-val-dir', '/validation/night',
                            '--fd-mixed-val-dir', '/validation/mix']
            args = self.args(*options)
            with patch('train.run_stage', side_effect=lambda args, stage, **kw: stage + '.pth') as run:
                result = run_pipeline(args)
            expected = ['baseline', 'dora', 'dora1'] + (['fd'] if enabled else []) + ['finetune']
            self.assertEqual([call.args[1] for call in run.call_args_list], expected)
            self.assertEqual(result, tuple(stage + '.pth' for stage in expected))
            self.assertEqual(run.call_args_list[-1].kwargs['parent_checkpoint'],
                             'fd.pth' if enabled else 'dora1.pth')

    def test_fd_requires_explicit_validation_and_valid_loss_weights(self):
        base = ['--stage', 'fd', '--dora1-checkpoint', '/dual.pth', '--router-mode', 'filename',
                '--fd-night-val-dir', '/val/night', '--fd-mixed-val-dir', '/val/mix']
        args = self.args(*base, '--fd-lambda-rec', '0', '--fd-lambda-con', '0')
        self.assertEqual(args.fd_lambda_rec, 0.)
        with patch('sys.stderr'):
            for options in (['--stage', 'fd'], base + ['--fd-temperature', 'nan'],
                            base + ['--fd-lambda-rec', '-1'], base + ['--fd-common-only']):
                with self.assertRaises(SystemExit):
                    self.args(*options)
        self.assertTrue(self.args(*base, '--fd-common-only', '--fd-lambda-rec', '0',
                                  '--fd-lambda-con', '0').fd_common_only)
