import functools
import random
import math
from PIL import Image

import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from einops import rearrange

from datasets import register
from utils import to_pixel_samples,to_pixel_samples_bias,make_coord


@register('sr-implicit-float-paired-test')
class SRImplicitFloatPaired(Dataset):

    def __init__(self, dataset, inp_size=None, augment=False, sample_q=None):
        self.dataset = dataset
        self.inp_size = inp_size
        self.augment = augment
        self.sample_q = sample_q


    def set_test_scale(self, evalscale):
        self.dataset.set_test_scale(evalscale)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        crop_lr, crop_hr = self.dataset[idx]

        if self.augment:
            hflip = random.random() < 0.5
            vflip = random.random() < 0.5
            dflip = random.random() < 0.5

            def augment(x):
                if hflip:
                    x = x.flip(-2)
                if vflip:
                    x = x.flip(-1)
                if dflip:
                    x = x.transpose(-2, -1)
                return x

            crop_lr = augment(crop_lr)
            crop_hr = augment(crop_hr)

        hr_coord, hr_rgb = to_pixel_samples(crop_hr.contiguous())

        if self.sample_q is not None:
            sample_lst = np.random.choice(
                len(hr_coord), self.sample_q, replace=False)
            hr_coord = hr_coord[sample_lst]
            hr_rgb = hr_rgb[sample_lst]

        cell = torch.ones_like(hr_coord)
        cell[:, 0] *= 2 / crop_hr.shape[-2]
        cell[:, 1] *= 2 / crop_hr.shape[-1]

        return {
            'inp': crop_lr,
            'coord': hr_coord,
            'cell': cell,
            'gt': hr_rgb
        }


@register("sr-implicit-float-paired")
class SRImplicitFloatPaired(Dataset):
    def __init__(self, dataset, inp_size=None, augment=False, sample_q=None):
        self.dataset = dataset
        self.inp_size = inp_size
        self.augment = augment
        self.sample_q = sample_q

    def set_test_scale(self, evalscale):
        self.dataset.set_test_scale(evalscale)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        img_lr, img_hr = self.dataset[idx]
        w, h = img_hr.shape[-2:]
        # print(img_lr.shape)

        s = img_hr.shape[-2] / img_lr.shape[-2]  # assume int scale
        # print(s)
        if self.inp_size is None:
            # h_lr, w_lr = img_lr.shape[-2:]
            # img_hr = img_hr[:, :int(h_lr * s), :int(w_lr * s)]
            crop_lr, crop_hr = img_lr, img_hr
        else:
            w_lr = self.inp_size
            x0 = random.randint(0, img_lr.shape[-2] - w_lr)
            y0 = random.randint(0, img_lr.shape[-1] - w_lr)
            crop_lr = img_lr[:, x0 : x0 + w_lr, y0 : y0 + w_lr]
            w_hr = round(w_lr * s)
            x1 = round(x0 * s)
            y1 = round(y0 * s)
            crop_hr = img_hr[:, x1 : x1 + w_hr, y1 : y1 + w_hr]

        if self.augment:
            hflip = random.random() < 0.5
            vflip = random.random() < 0.5
            dflip = random.random() < 0.5

            def augment(x):
                if hflip:
                    x = x.flip(-2)
                if vflip:
                    x = x.flip(-1)
                if dflip:
                    x = x.transpose(-2, -1)
                return x

            crop_lr = augment(crop_lr)
            crop_hr = augment(crop_hr)

        hr_coord, hr_rgb = to_pixel_samples(crop_hr.contiguous())

        if self.sample_q is not None:
            try:
                sample_lst = np.random.choice(
                    len(hr_coord), self.sample_q, replace=False
                )
                hr_coord = hr_coord[sample_lst]
                hr_rgb = hr_rgb[sample_lst]

            except:
                print(len(hr_coord), s)
        cell = torch.ones_like(hr_coord)
        cell[:, 0] *= 2 / crop_hr.shape[-2]
        cell[:, 1] *= 2 / crop_hr.shape[-1]

        return {
            "inp": crop_lr,
            "coord": hr_coord,
            "cell": cell,
            "gt": hr_rgb,
            "w": w,
            "h": h,
        }



def random_crop_patches(hr_tensor, gt_tensor, patch_size=48):
    """Crop 5 mini-patches (center + 4 random corner quadrants) and compute prior geometry."""
    h, w, _ = hr_tensor.shape

    x_grid = torch.linspace(-1, 1, w)
    y_grid = torch.linspace(-1, 1, h)
    center_x, center_y = x_grid[w // 2], y_grid[h // 2]

    hr_center_patch = hr_tensor[
        h // 2 - patch_size // 2 : h // 2 + patch_size // 2,
        w // 2 - patch_size // 2 : w // 2 + patch_size // 2,
        :,
    ]
    hr_patches = [hr_center_patch]

    gt_center_patch = gt_tensor[
        :,
        h // 2 - patch_size // 2 : h // 2 + patch_size // 2,
        w // 2 - patch_size // 2 : w // 2 + patch_size // 2,
    ]
    gt_patches = [gt_center_patch]

    prior = [h / patch_size, w / patch_size]

    quadrants = {
        "top_left": (0, 0, (w - patch_size) // 2, (h - patch_size) // 2),
        "bottom_left": (0, (h - patch_size) // 2, (w - patch_size) // 2, h - patch_size),
        "top_right": ((w - patch_size) // 2, 0, w - patch_size, (h - patch_size) // 2),
        "bottom_right": ((w - patch_size) // 2, (h - patch_size) // 2, w - patch_size, h - patch_size),
    }

    for _, (x1, y1, x2, y2) in quadrants.items():
        crop_x = random.randint(x1, max(x1, x2))
        crop_y = random.randint(y1, max(y1, y2))
        hr_patch = hr_tensor[crop_y : crop_y + patch_size, crop_x : crop_x + patch_size, :]
        hr_patches.append(hr_patch)

        gt_patch = gt_tensor[:, crop_y : crop_y + patch_size, crop_x : crop_x + patch_size]
        gt_patches.append(gt_patch)

        patch_center_x = x_grid[crop_x + patch_size // 2]
        patch_center_y = y_grid[crop_y + patch_size // 2]

        dx = patch_center_x - center_x
        dy = patch_center_y - center_y
        prior.extend((dx.item(), dy.item()))

    hr_patches = rearrange(torch.stack(hr_patches), "p h w c -> (p h w) c")
    gt_patches = rearrange(torch.stack(gt_patches), "p c h w -> (p h w) c")

    return hr_patches, gt_patches, torch.tensor(prior, dtype=torch.float32)


@register('sr-implicit-float-paired-patch')
class SRImplicitFloatPairedPatch(Dataset):
    """Patch-based dataset wrapper for joint L1 + Evaluator training (E-LMI+)."""

    def __init__(self, dataset, inp_size=48, augment=False, sample_q=None, patch_size=48):
        self.dataset = dataset
        self.inp_size = inp_size
        self.augment = augment
        self.sample_q = sample_q
        self.patch_size = patch_size

    def set_test_scale(self, evalscale):
        self.dataset.set_test_scale(evalscale)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        crop_lr, crop_hr = self.dataset[idx]

        if self.augment:
            hflip = random.random() < 0.5
            vflip = random.random() < 0.5
            dflip = random.random() < 0.5

            def augment(x):
                if hflip:
                    x = x.flip(-2)
                if vflip:
                    x = x.flip(-1)
                if dflip:
                    x = x.transpose(-2, -1)
                return x

            crop_lr = augment(crop_lr)
            crop_hr = augment(crop_hr)

        h_hr, w_hr = crop_hr.shape[-2], crop_hr.shape[-1]
        w_lr = self.inp_size

        hr_coord = make_coord((h_hr, w_hr), flatten=False)

        hr_patches, gt_patches, prior = random_crop_patches(
            hr_coord, crop_hr, patch_size=self.patch_size
        )

        hr_coord = rearrange(hr_coord, 'h w c -> (h w) c')
        hr_rgb = rearrange(crop_hr, 'c h w -> (h w) c')
        sample_lst = np.random.choice(len(hr_coord), w_lr * w_lr, replace=False)
        hr_coord = hr_coord[sample_lst]
        hr_rgb = hr_rgb[sample_lst]

        hr_coord = torch.cat([hr_coord, hr_patches], dim=0).contiguous()
        gt = torch.cat([hr_rgb, gt_patches], dim=0).contiguous()

        cell = torch.ones_like(hr_coord)
        cell[:, 0] *= 2 / h_hr
        cell[:, 1] *= 2 / w_hr

        return {
            "inp": crop_lr,
            "coord": hr_coord,
            "cell": cell,
            "gt": gt,
            "prior": prior,
        }
