"""Train a baseline and mutually exclusive DoRA/DoRA1 adapter branches."""

import argparse
import copy
import gc
import math
import os
import random

import numpy as np
import torch

from utils.regression_trainer_cosine_multibatch import RegTrainer


# Night fusion activation: "gelu", "relu", or "none". CLI overrides this value.
DEFAULT_FUSION_ACTIVATION = "gelu"


def parse_args():
    parser = argparse.ArgumentParser(description='Train Swin + MAN')
    parser.add_argument('--model-name', choices=['swin_l_trans', 'swin_t_trans'],
                        default='swin_t_trans',
                        help='Swin-L has 24 attention blocks; Swin-T has 12')
    parser.add_argument(
        '--stage', choices=['all', 'both', 'baseline', 'dora', 'dora1', 'finetune',
                            'fusion', 'joint', 'parallel'],
        default='dora1',
        help='all: baseline->DoRA->DoRA1->fusion->joint; parallel: fusion->joint')
    
    parser.add_argument('--data-dir', default='/home/mmslab-1080/Desktop/img2img-turbo/SHA/day',
                        help='clean baseline root containing train/ and val/')
    
    parser.add_argument('--dora-train-dir', default='/home/mmslab-1080/Desktop/img2img-turbo/SHA/night/train')
    parser.add_argument('--dora-val-dir', default='/home/mmslab-1080/Desktop/img2img-turbo/SHA/night/val')

    parser.add_argument('--dora1-train-dir', default='/home/mmslab-1080/Desktop/img2img-turbo/SHA/night/train',
                        help='DoRA1-stage training directory')
    parser.add_argument('--dora1-val-dir', default='/home/mmslab-1080/Desktop/img2img-turbo/SHA/day/val',
                        help='DoRA1-stage validation directory')
    
    parser.add_argument('--baseline-checkpoint', default='',
                        help='trained clean baseline .pth or .tar for DoRA-only training')
    parser.add_argument('--dora-checkpoint', default='',
                        help='trained DoRA .pth or .tar for DoRA1-only training')
    parser.add_argument('--dora1-checkpoint', default='',
                        help='best dual-DoRA checkpoint used to start fine-tuning')
    parser.add_argument('--fusion-checkpoint', default='',
                        help='completed fusion checkpoint used to start joint training')
    parser.add_argument('--fusion-train-dir',
                        default='/home/mmslab-1080/Desktop/img2img-turbo/SHA/night/train')
    parser.add_argument('--fusion-val-dir',
                        default='/home/mmslab-1080/Desktop/img2img-turbo/SHA/night/val')
    parser.add_argument('--fusion-epochs', type=int, default=50)
    parser.add_argument('--fusion-lr', type=float, default=1e-4)
    parser.add_argument('--fusion-activation', choices=['gelu', 'relu', 'none'],
                        default='gelu', help='night fusion activation; defaults to DEFAULT_FUSION_ACTIVATION in train.py')
    parser.add_argument('--fusion-alpha', type=float, default=0.1,
                        help='initial learnable residual fusion strength')
    parser.add_argument('--finetune-train-dir', '--joint-train-dir',
                        default='/home/mmslab-1080/Desktop/img2img-turbo/SHA/mix/train')
    parser.add_argument('--finetune-val-dir', '--joint-val-dir',
                        default='/home/mmslab-1080/Desktop/img2img-turbo/SHA/mix/val')
    parser.add_argument('--finetune-lr', type=float, default=1e-7)
    parser.add_argument('--finetune-epochs', type=int, default=50)
    parser.add_argument('--joint-lr', type=float, default=1e-7)
    parser.add_argument('--joint-epochs', type=int, default=50)
    parser.add_argument('--router-mode', choices=['classifier', 'filename'], default='classifier')
    parser.add_argument('--router-checkpoint',
                        default='')
    parser.add_argument('--pretrained-path',
                        default='pre_models/swin_large_patch4_window12_384_22k.pth',
                        help='official ImageNet-22K Swin-L checkpoint; also works with 256 crops')
    parser.add_argument('--no-pretrained-backbone', dest='pretrained_backbone',
                        action='store_false')
    
    parser.set_defaults(pretrained_backbone=True)
    parser.add_argument('--dora-rank', type=int, default=12)
    parser.add_argument('--dora-alpha', type=float, default=12.0)
    parser.add_argument('--dora1-rank', type=int, default=8)
    parser.add_argument('--dora1-alpha', type=float, default=8.0)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--save-dir', default='model')
    parser.add_argument('--save-all', action='store_true')
    parser.add_argument('--lr', type=float, default=5*1e-6)
    parser.add_argument('--dora-lr', type=float, default=2e-4)
    parser.add_argument('--dora1-lr', type=float, default=2e-4)
    parser.add_argument('--weight-decay', type=float, default=1e-5)
    parser.add_argument('--resume', default='',
                        help='continue the selected stage from its .tar checkpoint')
    
    parser.add_argument('--max-model-num', type=int, default=1)
    parser.add_argument('--pretrain-epochs', type=int, default=600,
                        help='number of clean baseline training epochs')
    parser.add_argument('--pretrain-val-epoch', type=int, default=5,
                        help='validate the baseline every N pretrain epochs')
    parser.add_argument('--pretrain-val-start', type=int, default=50,
                        help='first zero-based pretrain epoch eligible for validation')
    parser.add_argument('--dora-epochs', '--max-epoch', dest='dora_epochs',
                        type=int, default=1200,
                        help='number of DoRA training epochs')
    parser.add_argument('--dora-val-epoch', '--val-epoch', dest='dora_val_epoch',
                        type=int, default=5,
                        help='validate DoRA every N DoRA training epochs')
    parser.add_argument('--dora-val-start', '--val-start', dest='dora_val_start',
                        type=int, default=200,
                        help='first zero-based DoRA epoch eligible for validation')
    parser.add_argument('--dora1-epochs', type=int, default=1200,
                        help='number of parallel DoRA1-branch training epochs')
    parser.add_argument('--dora1-val-epoch', type=int, default=5,
                        help='validate DoRA1 every N epochs')
    parser.add_argument('--dora1-val-start', type=int, default=200,
                        help='first zero-based DoRA1 epoch eligible for validation')
    
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--device', default='0')
    parser.add_argument('--num-workers', type=int, default=8)
    parser.add_argument('--tensorboard-log-interval', type=int, default=10,
                        help='batch interval for TensorBoard and train.log loss')
    parser.add_argument('--is-gray', action='store_true')
    parser.add_argument('--crop-size', type=int, default=256)
    parser.add_argument('--downsample-ratio', type=int, default=16)
    parser.add_argument('--use-background', type=bool, default=True)
    parser.add_argument('--sigma', type=float, default=8.0)
    parser.add_argument('--background-ratio', type=float, default=0.15)
    parser.add_argument('--count-loss-weight', type=float, default=0.005,
                        help='weight of crop count L1; 0 restores the original objective')
    
    args = parser.parse_args()
    args.fusion_activation_explicit = args.fusion_activation is not None
    if args.fusion_activation is None:
        args.fusion_activation = DEFAULT_FUSION_ACTIVATION
    if args.fusion_activation not in ('gelu', 'relu', 'none'):
        parser.error('DEFAULT_FUSION_ACTIVATION must be gelu, relu, or none')
    if args.stage in ('fusion', 'parallel') and not (args.dora1_checkpoint or args.resume):
        parser.error('--stage fusion/parallel needs --dora1-checkpoint or --resume')
    if args.stage == 'parallel' and args.resume:
        parser.error('Resume one stage explicitly with --stage fusion or --stage joint')
    if args.stage == 'joint' and not (args.fusion_checkpoint or args.resume):
        parser.error('--stage joint needs --fusion-checkpoint or --resume')
    if args.stage in ('fusion', 'joint', 'parallel') and args.resume and not args.resume.endswith('.tar'):
        parser.error('Parallel resume requires last_checkpoint.tar')
    if args.fusion_epochs <= 0 or args.joint_epochs <= 0:
        parser.error('Fusion/joint epochs must be positive')
    if any(not math.isfinite(lr) or lr <= 0 for lr in (args.fusion_lr, args.joint_lr)):
        parser.error('Fusion/joint learning rates must be finite and positive')
    if not math.isfinite(args.fusion_alpha) or args.fusion_alpha < 0:
        parser.error('--fusion-alpha must be finite and nonnegative')
    if args.stage in ('fusion', 'joint', 'parallel', 'all') and args.downsample_ratio != 16:
        parser.error('Parallel MAN uses --downsample-ratio 16')
    if args.stage in ('joint', 'parallel', 'all') and args.router_mode == 'classifier' and not os.path.isfile(args.router_checkpoint):
        parser.error('Joint training requires --router-checkpoint; or use --router-mode filename')
    if not math.isfinite(args.count_loss_weight) or args.count_loss_weight < 0:
        parser.error('--count-loss-weight must be finite and nonnegative')
    if args.stage == 'dora' and not (args.baseline_checkpoint or args.resume):
        parser.error('--stage dora needs --baseline-checkpoint or --resume')
    if args.stage == 'dora1' and not (args.dora_checkpoint or args.resume):
        parser.error('--stage dora1 needs --dora-checkpoint or --resume')
    if args.stage in ('both', 'all') and args.dora_checkpoint != parser.get_default('dora_checkpoint'):
        parser.error('pipeline stages use their newly trained DoRA checkpoint; '
                     'do not pass --dora-checkpoint')
    if args.stage in ('dora1', 'all') and not (
            args.dora1_train_dir and args.dora1_val_dir):
        parser.error('--dora1-train-dir and --dora1-val-dir are required for '
                     'the DoRA1 stage')
    if args.stage == 'finetune' and not (args.dora1_checkpoint or args.resume):
        parser.error('--stage finetune needs --dora1-checkpoint or --resume')
    if args.finetune_epochs <= 0 or not math.isfinite(args.finetune_lr) or args.finetune_lr <= 0:
        parser.error('fine-tune epochs and learning rate must be positive and finite')
    if not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        parser.error('--weight-decay must be finite and nonnegative')
    if args.batch_size <= 0 or args.num_workers < 0 or args.downsample_ratio <= 0:
        parser.error('batch size and downsample ratio must be positive; workers nonnegative')
    if args.tensorboard_log_interval <= 0:
        parser.error('--tensorboard-log-interval must be positive')
    if args.stage in ('finetune', 'fusion', 'joint', 'parallel', 'all') and args.is_gray:
        parser.error('fine-tune uses RGB inputs to match evaluation; omit --is-gray')
    for name, epochs, val_epoch, val_start in (
        ('pretrain', args.pretrain_epochs, args.pretrain_val_epoch,
         args.pretrain_val_start),
        ('dora', args.dora_epochs, args.dora_val_epoch, args.dora_val_start),
        ('dora1', args.dora1_epochs, args.dora1_val_epoch,
         args.dora1_val_start),
    ):
        if epochs <= 0 or val_epoch <= 0 or val_start < 0:
            parser.error('{} epochs and validation interval must be positive; '
                         'validation start must be nonnegative'.format(name))
        if (((args.stage in ('both', 'all') and name in ('pretrain', 'dora')) or
             (args.stage == 'all' and name == 'dora1') or
             (args.stage == 'baseline' and name == 'pretrain') or
             (args.stage == 'dora' and name == 'dora') or
             (args.stage == 'dora1' and name == 'dora1')) and
                val_start >= epochs):
            parser.error('--{}-val-start must be less than --{}-epochs '
                         'to select a best checkpoint'.format(name, name))
    if args.crop_size <= 0 or args.crop_size % args.downsample_ratio:
        parser.error('--crop-size must be positive and divisible by --downsample-ratio')
    if args.dora_rank <= 0 or args.dora_alpha <= 0:
        parser.error('DoRA rank and alpha must be positive')
    if args.dora1_rank <= 0 or args.dora1_alpha <= 0:
        parser.error('DoRA1 rank and alpha must be positive')
    return args


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def run_stage(args, stage, parent_checkpoint=''):
    stage_args = copy.copy(args)
    stage_args.stage = stage
    if stage == 'baseline':
        stage_args.max_epoch = args.pretrain_epochs
        stage_args.val_epoch = args.pretrain_val_epoch
        stage_args.val_start = args.pretrain_val_start
    elif stage == 'dora':
        stage_args.max_epoch = args.dora_epochs
        stage_args.val_epoch = args.dora_val_epoch
        stage_args.val_start = args.dora_val_start
    elif stage == 'dora1':
        stage_args.max_epoch = args.dora1_epochs
        stage_args.val_epoch = args.dora1_val_epoch
        stage_args.val_start = args.dora1_val_start
    elif stage == 'fusion':
        stage_args.max_epoch = args.fusion_epochs
        stage_args.finetune_train_dir = args.fusion_train_dir
        stage_args.finetune_val_dir = args.fusion_val_dir
        # Stage 4 always trains/evaluates the night route, independently of names.
        stage_args.router_mode = 'filename'
    elif stage == 'joint':
        stage_args.max_epoch = args.joint_epochs
        stage_args.dora1_checkpoint = args.fusion_checkpoint
    else:
        stage_args.max_epoch = args.finetune_epochs
    stage_args.save_dir = os.path.join(args.save_dir, args.model_name, stage)
    stage_args.lr = {
        'baseline': args.lr, 'dora': args.dora_lr, 'dora1': args.dora1_lr,
        'finetune': args.finetune_lr,
        'fusion': args.fusion_lr, 'joint': args.joint_lr,
    }[stage]
    if parent_checkpoint:
        if stage == 'dora':
            stage_args.baseline_checkpoint = parent_checkpoint
        elif stage == 'dora1':
            stage_args.dora_checkpoint = parent_checkpoint
        elif stage in ('finetune', 'fusion', 'joint'):
            stage_args.dora1_checkpoint = parent_checkpoint
        stage_args.resume = ''
    seed_everything(stage_args.seed)
    if stage in ('fusion', 'joint'):
        from utils.parallel_trainer import ParallelTrainer
        trainer = ParallelTrainer(stage_args)
    elif stage == 'finetune':
        from utils.finetune_trainer import FineTuneTrainer
        trainer = FineTuneTrainer(stage_args)
    else:
        trainer = RegTrainer(stage_args)
    trainer.setup()
    trainer.train()
    return trainer.best_model_path


def run_pipeline(args):
    os.environ['CUDA_VISIBLE_DEVICES'] = '' if args.device == 'cpu' else args.device.strip()
    if args.stage == 'parallel':
        best_fusion = run_stage(args, 'fusion')
        if not best_fusion:
            raise RuntimeError('Fusion produced no best checkpoint')
        gc.collect()
        torch.cuda.empty_cache()
        best_joint = run_stage(args, 'joint', parent_checkpoint=best_fusion)
        return best_fusion, best_joint
    if args.stage in ('both', 'all'):
        best_baseline = run_stage(args, 'baseline')
        if not best_baseline:
            raise RuntimeError('Baseline produced no best checkpoint')
        gc.collect()
        torch.cuda.empty_cache()
        best_dora = run_stage(args, 'dora', parent_checkpoint=best_baseline)
        if args.stage == 'both':
            return best_baseline, best_dora
        gc.collect()
        torch.cuda.empty_cache()
        best_dora1 = run_stage(args, 'dora1', parent_checkpoint=best_dora)
        gc.collect()
        torch.cuda.empty_cache()
        best_fusion = run_stage(args, 'fusion', parent_checkpoint=best_dora1)
        gc.collect()
        torch.cuda.empty_cache()
        best_joint = run_stage(args, 'joint', parent_checkpoint=best_fusion)
        return best_baseline, best_dora, best_dora1, best_fusion, best_joint
    return run_stage(args, args.stage)


if __name__ == '__main__':
    run_pipeline(parse_args())
