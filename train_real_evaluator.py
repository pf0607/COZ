""" Train arbitrary-scale SR models (e.g., E-LMI+) with L1 + 5-patch Evaluator loss.

    Config:
        train_dataset:
          dataset: $spec; wrapper: $spec; batch_size:
        val_dataset:
          dataset: $spec; wrapper: $spec; batch_size:
        (data_norm):
            inp: {sub: []; div: []}
            gt: {sub: []; div: []}
        (eval_type):
        (eval_bsize):

        model: $spec
        optimizer: $spec
        epoch_max:
        (multi_step_lr):
            milestones: []; gamma: 0.5
        (resume): *.pth

        (epoch_val): ; (epoch_save):
"""

import argparse
import os

import yaml
import torch
import torch.nn as nn
from tqdm import tqdm
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import MultiStepLR
import torchvision
from torchvision import transforms
import lightning.pytorch as pl
from einops import rearrange

import datasets
import models
import utils
from test_real import eval_psnr


class Evaluator(pl.LightningModule):

    def __init__(self, encoder, resnet="resnet50", *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

        self.encoder = encoder
        if resnet == "resnet50":
            self.encoder.fc = nn.Sequential(
                nn.Linear(2048, 512),
                nn.PReLU(),
                nn.Linear(512, 128),
                nn.PReLU(),
                nn.Linear(128, 1),
            )
        else:
            self.encoder.fc = nn.Sequential(
                nn.Linear(512, 128),
                nn.PReLU(),
                nn.Linear(128, 1),
            )

        self.weight = nn.Sequential(nn.Linear(10, 5), nn.PReLU(), nn.Softmax(dim=-1))
        self.norm = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    def forward(self, x, prior):
        B, P, _, _, _ = x.shape
        x = rearrange(x, 'b p c h w -> (b p) c h w')
        x = self.norm(x)
        x = self.encoder(x)
        x = rearrange(x, '(b p) s -> b p s', b=B, p=P)

        x = self.weight(prior).unsqueeze(-1) * x
        x = x.sum(dim=1)

        return x


class EvaluatorLoss(nn.Module):
    def __init__(self, ckpt, resnet="resnet50"):
        super().__init__()
        encoder = torchvision.models.__dict__[resnet](num_classes=1)
        self.evaluator = Evaluator.load_from_checkpoint(ckpt, encoder=encoder, resnet=resnet)
        self.evaluator.eval()
        for param in self.evaluator.parameters():
            param.requires_grad = False

    def forward(self, x, prior):
        return torch.sigmoid(self.evaluator(x, prior)).mean()


def make_data_loader(spec, tag=''):
    if spec is None:
        return None

    dataset = datasets.make(spec['dataset'])
    dataset = datasets.make(spec['wrapper'], args={'dataset': dataset})

    log('{} dataset: size={}'.format(tag, len(dataset)))

    loader = DataLoader(
        dataset,
        batch_size=spec['batch_size'],
        shuffle=(tag == 'train'),
        num_workers=16,
        pin_memory=True,
    )
    return loader


def make_data_loaders():
    train_loader = make_data_loader(config.get('train_dataset'), tag='train')
    val_loader = make_data_loader(config.get('val_dataset'), tag='val')
    return train_loader, val_loader


def prepare_training():
    if config.get('resume') is not None:
        sv_file = torch.load(config['resume'])
        model = models.make(sv_file['model'], load_sd=True).cuda()
        optimizer = utils.make_optimizer(model.parameters(), sv_file['optimizer'], load_sd=True)
        epoch_start = sv_file['epoch'] + 1
        if config.get('multi_step_lr') is None:
            lr_scheduler = None
        else:
            lr_scheduler = MultiStepLR(optimizer, **config['multi_step_lr'])
        if lr_scheduler is not None:
            for _ in range(epoch_start - 1):
                lr_scheduler.step()
    else:
        model = models.make(config['model']).cuda()
        optimizer = utils.make_optimizer(model.parameters(), config['optimizer'])
        epoch_start = 1
        if config.get('multi_step_lr') is None:
            lr_scheduler = None
        else:
            lr_scheduler = MultiStepLR(optimizer, **config['multi_step_lr'])

    log('model: #params={}'.format(utils.compute_num_params(model, text=True)))
    return model, optimizer, epoch_start, lr_scheduler


def train(train_loader, model, optimizer, evaluator_loss_fn, eval_weight, patch_size=48):
    model.train()
    loss_fn = nn.L1Loss()
    train_loss = utils.Averager()
    eval_loss = utils.Averager()

    data_norm = config['data_norm']
    t = data_norm['inp']
    inp_sub = torch.FloatTensor(t['sub']).view(1, -1, 1, 1).cuda()
    inp_div = torch.FloatTensor(t['div']).view(1, -1, 1, 1).cuda()
    t = data_norm['gt']
    gt_sub = torch.FloatTensor(t['sub']).view(1, 1, -1).cuda()
    gt_div = torch.FloatTensor(t['div']).view(1, 1, -1).cuda()

    for batch in tqdm(train_loader, leave=False, desc='train'):
        for k, v in batch.items():
            batch[k] = v.cuda()

        inp = (batch['inp'] - inp_sub) / inp_div
        pred = model(inp, batch['coord'], batch['cell'])
        gt = (batch['gt'] - gt_sub) / gt_div

        loss_l1 = loss_fn(pred, gt)
        train_loss.add(loss_l1.item())

        pred_rgb = (pred * gt_div + gt_sub).clamp(0, 1)
        w_lr = inp.shape[-1]
        pred_patches = rearrange(
            pred_rgb[:, w_lr * w_lr:, :],
            'b (p h w) c -> b p c h w',
            p=5,
            h=patch_size,
            w=patch_size,
        )
        loss_e = evaluator_loss_fn(pred_patches, batch['prior'])
        eval_loss.add(loss_e.item())

        loss = loss_l1 + loss_e * eval_weight

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        pred = None
        loss_l1 = None
        loss_e = None

    return train_loss.item(), eval_loss.item()


def main(config_, save_path, evaluator_loss_fn, eval_weight, patch_size=48):
    global config, log, writer
    config = config_
    log, writer = utils.set_save_path(save_path)
    with open(os.path.join(save_path, 'config.yaml'), 'w') as f:
        yaml.dump(config, f, sort_keys=False)

    train_loader, val_loader = make_data_loaders()
    if config.get('data_norm') is None:
        config['data_norm'] = {'inp': {'sub': [0], 'div': [1]}, 'gt': {'sub': [0], 'div': [1]}}

    model, optimizer, epoch_start, lr_scheduler = prepare_training()

    n_gpus = len(os.environ['CUDA_VISIBLE_DEVICES'].split(','))
    if n_gpus > 1:
        model = nn.parallel.DataParallel(model)

    epoch_max = config['epoch_max']
    epoch_val = config.get('epoch_val')
    epoch_save = config.get('epoch_save')
    max_val_v = [-1e18, -1e18, -1e18, -1e18]
    count = 0
    timer = utils.Timer()

    for epoch in range(epoch_start, epoch_max + 1):
        t_epoch_start = timer.t()
        log_info = ['epoch {}/{}'.format(epoch, epoch_max)]

        writer.add_scalar('lr', optimizer.param_groups[0]['lr'], epoch)

        train_loss, e_loss = train(
            train_loader, model, optimizer, evaluator_loss_fn, eval_weight, patch_size=patch_size
        )
        if lr_scheduler is not None:
            lr_scheduler.step()

        log_info.append('train: loss_l1={:.4f} loss_eval={:.4f}'.format(train_loss, e_loss))
        writer.add_scalars('loss', {'train': train_loss, 'evaluator': e_loss}, epoch)

        if n_gpus > 1:
            model_ = model.module
        else:
            model_ = model
        model_spec = config['model']
        model_spec['sd'] = model_.state_dict()
        optimizer_spec = config['optimizer']
        optimizer_spec['sd'] = optimizer.state_dict()
        sv_file = {'model': model_spec, 'optimizer': optimizer_spec, 'epoch': epoch}

        torch.save(sv_file, os.path.join(save_path, 'epoch-last.pth'))

        if (epoch_save is not None) and (epoch % epoch_save == 0):
            torch.save(sv_file, os.path.join(save_path, 'epoch-{}.pth'.format(epoch)))

        if (epoch_val is not None) and (epoch % epoch_val == 0):
            if n_gpus > 1 and (config.get('eval_bsize') is not None):
                model_ = model.module
            else:
                model_ = model

            eval_scale_list = config.get('eval_scale')
            for eval_scale in eval_scale_list:
                val_res = eval_psnr(
                    val_loader,
                    model_,
                    data_norm=config['data_norm'],
                    eval_type=config.get('eval_type'),
                    eval_bsize=config.get('eval_bsize'),
                    eval_scale=eval_scale,
                )

                log_info.append('scale: {} ,val: psnr={:.4f}'.format(eval_scale, val_res))
                writer.add_scalars('psnr', {'scale': eval_scale, 'val': val_res}, epoch)

                for i in range(len(max_val_v)):
                    if val_res > max_val_v[i]:
                        if count >= len(max_val_v):
                            k = len(max_val_v) - 1
                            os.remove(os.path.join(save_path, f'epoch-best{len(max_val_v)-1}.pth'))
                        else:
                            k = count
                        for j in range(k, i, -1):
                            max_val_v[j] = max_val_v[j - 1]
                            previous_file_path = os.path.join(save_path, f'epoch-best{j - 1}.pth')
                            new_file_path = os.path.join(save_path, f'epoch-best{j}.pth')
                            os.rename(previous_file_path, new_file_path)

                        max_val_v[i] = val_res
                        torch.save(sv_file, os.path.join(save_path, f'epoch-best{i}.pth'))
                        count += 1
                        break

        t = timer.t()
        prog = (epoch - epoch_start + 1) / (epoch_max - epoch_start + 1)
        t_epoch = utils.time_text(t - t_epoch_start)
        t_elapsed, t_all = utils.time_text(t), utils.time_text(t / prog)
        log_info.append('{} {}/{}'.format(t_epoch, t_elapsed, t_all))

        log(', '.join(log_info))
        writer.flush()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train E-LMI+ with L1 + 5-patch Evaluator loss.')
    parser.add_argument('--config', required=True)
    parser.add_argument('--name', default=None)
    parser.add_argument('--tag', default=None)
    parser.add_argument('--gpu', default='0')
    parser.add_argument('--eval_weight', type=float, default=0.02)
    parser.add_argument('--resnet', type=str, default='resnet50', choices=['resnet18', 'resnet34', 'resnet50'])
    parser.add_argument('--evaluator_ckpt', type=str, required=True)
    parser.add_argument('--patch_size', type=int, default=48)
    args = parser.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu

    evaluator_loss_fn = EvaluatorLoss(args.evaluator_ckpt, resnet=args.resnet).cuda()

    with open(args.config, 'r') as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
        print('config loaded.')

    save_name = args.name
    if save_name is None:
        save_name = '_' + args.config.split('/')[-1][:-len('.yaml')]
    if args.tag is not None:
        save_name += '_' + args.tag
    save_path = os.path.join('./save', save_name)

    main(config, save_path, evaluator_loss_fn, args.eval_weight, patch_size=args.patch_size)
