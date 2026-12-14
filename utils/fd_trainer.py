"""Joint paired training of FD, MAN encoder and density head on fixed features."""
import copy
import logging
import os
import random
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from datasets.crowd import Crowd
from datasets.fd_crowd import PairedCrowd, paired_collate
from losses.bay_loss import Bay_Loss
from losses.count_loss import count_l1_loss
from losses.fd_loss import decomposition_losses
from losses.post_prob import Post_Prob
from models.day_night_router import load_day_night_router
from test import build_dual_dora_model, evaluate
from utils.finetune_trainer import (FineTuneTrainer, atomic_save, dataset_manifest,
                                   file_digest, load_training_checkpoint,
                                   ranked_candidates, validate_resume_config)
from utils.regression_trainer_cosine_multibatch import seed_worker


def counting_losses(density, features, probabilities, targets, criterion, weight):
    bayesian = criterion(probabilities, targets, density)
    cosine = density.new_zeros(())
    for feature in features:
        cosine = cosine + (1 - F.cosine_similarity(
            feature, feature.mean(1, keepdim=True), dim=2, eps=1e-5)).sum(1).mean()
    count = count_l1_loss(density, targets)
    return bayesian + cosine + weight * count, dict(bayesian=bayesian, cosine=cosine, count=count)


def paired_objective(model, batch, device, post_prob, criterion, args):
    normal, low, points, targets, sizes = batch
    points = [p.to(device) for p in points]
    targets = [t.to(device) for t in targets]
    probabilities = post_prob(points, sizes.to(device))
    normal_route = 'dora' if args.fd_route_mode == 'same_night' else 'dora1'
    results = [model(image.to(device), route=route, fd_training=True)
               for image, route in ((normal, normal_route), (low, 'dora'))]
    density_loss = normal.new_zeros(()).to(device)
    logs = {}
    for name, (density, features, parts) in zip(('normal', 'low'), results):
        loss, terms = counting_losses(density, features, probabilities, targets,
                                     criterion, args.count_loss_weight)
        density_loss = density_loss + loss
        terms['weighted_count'] = args.count_loss_weight * terms['count']
        for key, value in terms.items():
            logs[name + '/' + key] = value
        for key in ('input', 'common'):
            # Feature statistics diagnose CBAM attenuation, without retaining graphs.
            value = parts[key].detach().float()
            logs[name + '/' + key + '_mean'] = value.mean()
            logs[name + '/' + key + '_std'] = value.std(unbiased=False)
            logs[name + '/' + key + '_abs_mean'] = value.abs().mean()
    reconstruction, consistency = decomposition_losses(results[0][2], results[1][2], args.fd_temperature)
    logs.update(density=density_loss, rec=reconstruction, con=consistency,
                weighted_rec=args.fd_lambda_rec * reconstruction,
                weighted_con=args.fd_lambda_con * consistency)
    total = density_loss + logs['weighted_rec'] + logs['weighted_con']
    logs['total'] = total
    if not all(torch.isfinite(value).all() for value in logs.values()):
        raise ValueError('Non-finite FD objective/statistics')
    return total, {key: value.detach().item() for key, value in logs.items()}


class FDTrainer(FineTuneTrainer):
    def setup(self):
        args = self.args
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        resumed = load_training_checkpoint(args.resume) if args.resume else None
        if resumed and (resumed.get('stage') != 'fd' or any(key not in resumed for key in
                        ('optimizer_state_dict', 'config', 'rng', 'ranking', 'global_step'))):
            raise ValueError('FD resume requires an FD last_checkpoint.tar')
        train_root = args.fd_train_dir or os.path.join(args.data_dir, 'train')
        self.train_data = PairedCrowd(train_root, args.crop_size, args.downsample_ratio,
                                      night_root=args.fd_paired_night_dir or None,
                                      night_prefix=args.fd_night_prefix)
        logging.info('FD paired source: %s', 'existing night images' if args.fd_paired_night_dir
                     else 'on-the-fly physics degradation')
        self.val_roots = dict(day=args.fd_day_val_dir or os.path.join(args.data_dir, 'val'),
                              night=args.fd_night_val_dir, mix=args.fd_mixed_val_dir)
        self.config = {key: getattr(args, key) for key in (
            'model_name', 'dora_rank', 'dora_alpha', 'dora1_rank', 'dora1_alpha',
            'crop_size', 'downsample_ratio', 'batch_size', 'num_workers', 'seed',
            'sigma', 'background_ratio', 'use_background', 'count_loss_weight',
            'fd_route_mode', 'fd_common_only', 'fd_temperature', 'fd_lambda_rec',
            'fd_lambda_con', 'fd_reduction_ratio', 'fd_kernel_size', 'lr',
            'weight_decay', 'router_mode')}
        self.config.update(train_root=os.path.realpath(train_root),
                           train_manifest=dataset_manifest(self.train_data),
                           val_roots={k: os.path.realpath(v) for k, v in self.val_roots.items()},
                           router_digest=file_digest(args.router_checkpoint) if args.router_mode == 'classifier' else None,
                           code_digests={name: file_digest(Path(__file__).resolve().parents[1] / name) for name in (
                               'models/feature_decomposition.py', 'losses/fd_loss.py',
                               'datasets/crowd.py', 'datasets/fd_crowd.py', 'datasets/low_illumination_degrading.py',
                               'utils/fd_trainer.py', 'models/swin_c_multibatch.py',
                               'losses/bay_loss.py', 'losses/count_loss.py', 'losses/post_prob.py')},
                           trainable_modules=('fd', 'encoder', 'reg_layer_0'),
                           schema_version=2)
        self.config['paired_source'] = ('existing_night' if self.train_data.night_paths is not None
                                        else 'physics_degradation')
        self.config['paired_night_root'] = (os.path.realpath(args.fd_paired_night_dir)
                                            if args.fd_paired_night_dir else None)
        self.config['paired_night_prefix'] = (args.fd_night_prefix if args.fd_paired_night_dir else None)
        self.config['paired_night_manifest'] = ([(os.path.basename(path), file_digest(path))
                                                for path in self.train_data.night_paths]
                                               if self.train_data.night_paths is not None else None)
        self.config['val_manifests'] = {}
        if not len(self.train_data):
            raise ValueError('FD normal-light train directory is empty')
        for domain, root in self.val_roots.items():
            data = Crowd(root, args.crop_size, args.downsample_ratio, False, 'val')
            if not len(data):
                raise ValueError('Empty FD validation directory: ' + domain)
            self.config['val_manifests'][domain] = dataset_manifest(data)
        if resumed:
            validate_resume_config(resumed['config'], self.config)
            if args.max_epoch < resumed['epoch']:
                raise ValueError('FD epochs precede completed epoch')
            for row in resumed['ranking']:
                if not os.path.isfile(os.path.join(self.save_dir, row['filename'])):
                    raise FileNotFoundError(row['filename'])
        source = args.resume or args.dora1_checkpoint
        checkpoint = resumed or load_training_checkpoint(source)
        if 'model_state_dict' in checkpoint:
            if checkpoint.get('stage') != ('fd' if resumed else 'dora1'):
                raise ValueError('FD starts from DoRA1, or resumes an FD checkpoint')
            for key in ('model_name', 'dora_rank', 'dora_alpha', 'dora1_rank', 'dora1_alpha'):
                if checkpoint.get(key) != getattr(args, key):
                    raise ValueError('FD source configuration differs: ' + key)
        model_args = copy.copy(args)
        model_args.dual_route = 'dora'
        self.model = build_dual_dora_model(model_args, source)
        if not resumed:
            self.model.attach_fd(args.fd_reduction_ratio, args.fd_kernel_size, args.fd_common_only)
        self.model.to(self.device)
        self.model.enable_fd_training()
        if not args.fd_lambda_rec and self.model.fd.unique is not None:
            self.model.fd.unique.requires_grad_(False)
        trainable = [(n, p) for n, p in self.model.named_parameters() if p.requires_grad]
        if not trainable or any(not n.startswith(('fd.', 'encoder.', 'reg_layer_0.'))
                                for n, _ in trainable):
            raise RuntimeError('FD stage must train only FD, MAN encoder and density head parameters')
        self.trainable_count = sum(p.numel() for _, p in trainable)
        total = sum(p.numel() for p in self.model.parameters())
        for name, parameter in trainable:
            logging.info('FD trainable %s: %d', name, parameter.numel())
        logging.info('FD trainable %d / %d (%.6f%%)', self.trainable_count, total,
                     100 * self.trainable_count / total)
        self.optimizer = torch.optim.Adam([p for _, p in trainable], lr=args.lr,
                                          weight_decay=args.weight_decay)
        self.router = None
        if args.router_mode == 'classifier':
            self.router = load_day_night_router(args.router_checkpoint).to(self.device).eval()
            self.router.requires_grad_(False)
        self.generator = torch.Generator().manual_seed(args.seed)
        self.loader = DataLoader(self.train_data, batch_size=args.batch_size, shuffle=True,
                                 num_workers=args.num_workers, collate_fn=paired_collate,
                                 worker_init_fn=seed_worker, generator=self.generator)
        self.post_prob = Post_Prob(args.sigma, args.crop_size, args.downsample_ratio,
                                   args.background_ratio, args.use_background, self.device)
        self.criterion = Bay_Loss(args.use_background, self.device)
        self.ranking = resumed['ranking'] if resumed else []
        self.completed_epoch = resumed['epoch'] if resumed else 0
        self.global_step = resumed['global_step'] if resumed else 0
        self.origin = resumed['origin'] if resumed else os.path.abspath(source)
        self.origin_digest = resumed['origin_digest'] if resumed else file_digest(source)
        self.eval_args = SimpleNamespace(crop_size=args.crop_size, downsample_ratio=16,
                                         num_workers=args.num_workers, split='val')
        self.writer = SummaryWriter(os.path.join(self.save_dir, 'tensorboard'),
                                    purge_step=self.completed_epoch + 1 if resumed else None)
        self.best_model_path = None
        if resumed:
            self.optimizer.load_state_dict(resumed['optimizer_state_dict'])
            random.setstate(resumed['rng']['python'])
            np.random.set_state(resumed['rng']['numpy'])
            torch.set_rng_state(resumed['rng']['torch'])
            self.generator.set_state(resumed['rng']['loader'])
            if torch.cuda.is_available() and resumed['rng']['cuda'] is not None:
                torch.cuda.set_rng_state_all(resumed['rng']['cuda'])
        else:
            # Evaluate random FD explicitly; never persist it as trained weights.
            self.validation(0, 'off', 'epoch0_fd_off')
            previous = self.model.fd_trained
            try:
                self.model.fd_trained = True
                self.validation(0, 'night_only', 'epoch0_random_fd')
            finally:
                self.model.fd_trained = previous

    def weights(self, epoch):
        metadata = {key: getattr(self.args, key) for key in
                    ('model_name', 'dora_rank', 'dora_alpha', 'dora1_rank', 'dora1_alpha')}
        return dict(metadata, stage='fd', adapter_type='parallel_dora_dora1', epoch=epoch,
                    model_state_dict=self.model.state_dict(), config=self.config,
                    origin=self.origin, origin_digest=self.origin_digest,
                    fd=dict(architecture='parallel_cbam_v1', config=self.model.fd_config,
                            trained=self.model.fd_trained, mode='night_only',
                            route_mode=self.args.fd_route_mode))

    def validation(self, epoch, mode='night_only', label='val'):
        previous_mode = self.model.fd_mode
        previous_route = self.model.adapter_route
        self.model.eval()
        self.model.fd_mode = mode
        results = {}
        try:
            for domain, root in self.val_roots.items():
                self.model.set_adapter_route('dora' if domain == 'night' else 'dora1')
                routing = self.args.router_mode if domain == 'mix' else 'fixed'
                metrics = evaluate(self.model, root, self.eval_args, self.device,
                                   label + ' ' + domain, router_mode=routing,
                                   image_router=self.router, domain=domain)
                results[domain] = metrics
                for key in ('mae', 'rmse'):
                    self.writer.add_scalar(label + '/' + domain + '/' + key, metrics[key], epoch)
                logging.info('FD %s epoch %d %s route=%s MAE %.6f RMSE %.6f',
                             label, epoch, domain, routing, metrics['mae'], metrics['rmse'])
        finally:
            self.model.fd_mode = previous_mode
            self.model.set_adapter_route(previous_route)
        return results

    def validate_and_save(self, epoch):
        metrics = self.validation(epoch)['night']
        ranking = ranked_candidates(self.ranking, epoch, metrics['mae'], metrics['rmse'])
        if any(row['epoch'] == epoch for row in ranking):
            atomic_save(self.weights(epoch), os.path.join(self.save_dir,
                        'best_epoch_{:03d}.pth'.format(epoch)))
        self.ranking = ranking
        checkpoint = self.weights(epoch)
        checkpoint.update(optimizer_state_dict=self.optimizer.state_dict(), ranking=ranking,
                          global_step=self.global_step,
                          rng=dict(python=random.getstate(), numpy=np.random.get_state(),
                                   torch=torch.get_rng_state(), loader=self.generator.get_state(),
                                   cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None))
        atomic_save(checkpoint, os.path.join(self.save_dir, 'last_checkpoint.tar'))
        self.sync_ranking()
        self.completed_epoch = epoch
        self.best_model_path = os.path.join(self.save_dir, ranking[0]['filename'])
        self.writer.flush()

    def train(self):
        try:
            if self.ranking:
                self.sync_ranking()
            for epoch in range(self.completed_epoch + 1, self.args.max_epoch + 1):
                self.model.fd_train_mode()
                totals, seen = {}, 0
                for batch in tqdm(self.loader, desc='FD epoch ' + str(epoch)):
                    self.optimizer.zero_grad(set_to_none=True)
                    loss, logs = paired_objective(self.model, batch, self.device,
                                                  self.post_prob, self.criterion, self.args)
                    loss.backward()
                    for name, parameter in self.model.named_parameters():
                        if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
                            raise ValueError('Non-finite FD gradient: ' + name)
                    self.optimizer.step()
                    self.model.fd_trained = True
                    size = len(batch[0])
                    seen += size
                    for key, value in logs.items():
                        totals[key] = totals.get(key, 0.) + value * size
                        if self.global_step % self.args.tensorboard_log_interval == 0:
                            self.writer.add_scalar('train_step/' + key, value, self.global_step)
                    if self.global_step % self.args.tensorboard_log_interval == 0:
                        logging.info('FD epoch %d step %d %s', epoch, self.global_step, logs)
                    self.global_step += 1
                for key, value in totals.items():
                    self.writer.add_scalar('train/' + key, value / seen, epoch)
                self.writer.add_scalar('train/lr', self.optimizer.param_groups[0]['lr'], epoch)
                self.writer.add_scalar('train/trainable_parameters', self.trainable_count, epoch)
                logging.info('FD epoch %d LR %g trainable %d losses/stats %s', epoch,
                             self.optimizer.param_groups[0]['lr'], self.trainable_count,
                             {key: value / seen for key, value in totals.items()})
                self.validate_and_save(epoch)
            if self.ranking:
                self.best_model_path = os.path.join(self.save_dir, self.ranking[0]['filename'])
        finally:
            self.writer.close()
