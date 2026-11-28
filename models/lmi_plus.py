import torch
import torch.nn as nn
import torch.nn.functional as F

import models
from models import register
from utils import make_coord


@register('lmi-plus')
class LMIPlus(nn.Module):
    """Local Mix Implicit Plus Network (LMI+) with Local Implicit Kernel Estimator (LIKE)."""

    def __init__(
        self,
        encoder_spec,
        imnet_spec=None,
        local_ensemble=True,
        feat_unfold=True,
        cell_decode=True,
        with_area=True,
        comp_n_channel=32,
        r=3,
        kernel_size=5,
        cx_dim=64,
        cx_e_ks=3,
    ):
        super().__init__()
        self.local_ensemble = local_ensemble
        self.feat_unfold = feat_unfold
        self.cell_decode = cell_decode
        self.with_area = with_area
        self.r = r
        self.kernel_size = kernel_size

        self.encoder = models.make(encoder_spec)

        if imnet_spec is not None:
            imnet_in_dim = self.encoder.out_dim
            self.imnet = models.make(
                imnet_spec,
                args={'dim': imnet_in_dim, 'num_patch': kernel_size * kernel_size},
            )
        else:
            self.imnet = None

        metanet_spec = {
            'name': 'mlp',
            'args': {
                'in_dim': kernel_size * kernel_size * 2 + 1,
                'out_dim': imnet_in_dim * kernel_size * kernel_size,
                'hidden_list': [imnet_in_dim],
            },
        }
        self.metanet = models.make(metanet_spec)

        self.compressor = nn.Conv2d(imnet_in_dim, comp_n_channel, 1)

        ke_dim = kernel_size * kernel_size
        self.kernel_est_conv = nn.Conv2d(cx_dim * 4, ke_dim, 2 * r + 1, 2 * r + 1)

        if not local_ensemble:
            ke_dim *= 4
            cx_dim *= 4

        self.cx_encoder_conv = nn.Conv2d(comp_n_channel, cx_dim, cx_e_ks, padding=1)

        self.ca = nn.Sequential(nn.Linear(8, cx_dim * 4), nn.PReLU(), nn.Softmax(dim=2))

    def gen_feat(self, inp):
        self.feat = self.encoder(inp)

        comp_feat = self.compressor(self.feat)
        self.cx = self.cx_encoder_conv(comp_feat)

        return self.feat

    def query_rgb(self, coord, cell=None):
        feat = self.feat
        feat_rgb = self.inp

        cx = self.cx
        r = self.r
        r_area = (2 * r + 1) * (2 * r + 1)
        N, q_sample = coord.shape[:2]
        kernel_size = self.kernel_size
        ks_2 = kernel_size * kernel_size

        feat_coord = (
            make_coord(feat.shape[-2:], flatten=False)
            .to(feat.device)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .expand(feat.shape[0], 2, *feat.shape[-2:])
        )

        if self.local_ensemble:
            vx_lst = [-1, 1]
            vy_lst = [-1, 1]
            eps_shift = 1e-6
        else:
            vx_lst, vy_lst, eps_shift = [0], [0], 0

        rh = cell[:, 0, 0]
        rw = cell[:, 0, 1]

        delta_h = []
        for h, w in zip(rh, rw):
            dh = torch.linspace(-r * h, r * h, 2 * r + 1).to(feat.device)
            dw = torch.linspace(-r * w, r * w, 2 * r + 1).to(feat.device)
            delta_h.append(torch.stack(torch.meshgrid(dh, dw, indexing="ij"), axis=-1))
        delta_h = torch.stack(delta_h).reshape(N, 1, r_area, 2)

        rx = 2 / feat.shape[-2] / 2
        ry = 2 / feat.shape[-1] / 2

        q_cx = []
        rel_coords = []
        center_idx = (2 * r + 1) * (2 * r + 1) // 2
        for vx in vx_lst:
            for vy in vy_lst:
                coord_ = coord.clone()
                coord_[:, :, 0] += vx * rx + eps_shift
                coord_[:, :, 1] += vy * ry + eps_shift
                coord_.clamp_(-1 + 1e-6, 1 - 1e-6)
                coord_ = coord_.unsqueeze(2) + delta_h

                # q_coord -> [N, q_sample, r_area, 2]
                q_coord = (
                    F.grid_sample(
                        feat_coord,
                        coord_.flip(-1),
                        mode="nearest",
                        align_corners=False,
                    )
                    .permute(0, 2, 3, 1)
                    .contiguous()
                )

                center_coord = q_coord[:, :, center_idx, :]
                rel_coord = coord - center_coord
                rel_coord[:, :, 0] *= feat.shape[-2]
                rel_coord[:, :, 1] *= feat.shape[-1]
                rel_coords.append(rel_coord)

                q_cx_i = (
                    F.grid_sample(
                        cx,
                        q_coord.flip(-1),
                        mode="nearest",
                        align_corners=False,
                    )
                    .permute(0, 2, 1, 3)
                    .contiguous()
                )
                q_cx.append(q_cx_i)

        q_cx = torch.cat(q_cx, dim=2).reshape(N * q_sample, -1, 2 * r + 1, 2 * r + 1)
        ca_attn = self.ca(torch.cat(rel_coords, dim=-1)).reshape(N * q_sample, -1, 1, 1)
        q_cx = q_cx * ca_attn + q_cx
        # q_kernel -> [N, q_sample, kernel_size * kernel_size, 1]
        q_kernel = self.kernel_est_conv(q_cx).reshape(N, q_sample, -1, 1)

        # normalize
        q_kernel = q_kernel.softmax(dim=-2)

        rh = 2 / feat.shape[-2]
        rw = 2 / feat.shape[-1]
        half_ks = kernel_size // 2

        dh = torch.linspace(-half_ks * rh, half_ks * rh, kernel_size).to(feat.device)
        dw = torch.linspace(-half_ks * rw, half_ks * rw, kernel_size).to(feat.device)
        delta_l = torch.stack(torch.meshgrid(dh, dw, indexing="ij"), axis=-1).reshape(
            1, 1, kernel_size * kernel_size, 2
        )

        q_coord = (
            F.grid_sample(
                feat_coord,
                coord.flip(-1).unsqueeze(1),
                mode="nearest",
                align_corners=False,
            )
            .permute(0, 3, 2, 1)
            .contiguous()
        )

        q_coord = q_coord + delta_l

        rel_coord = coord.unsqueeze(-2) - q_coord.squeeze(-2)
        rel_coord[:, :, :, 0] *= feat.shape[-2]
        rel_coord[:, :, :, 1] *= feat.shape[-1]

        q_feat = (
            F.grid_sample(
                feat,
                q_coord.flip(-1),
                mode="nearest",
                align_corners=False,
            )
            .permute(0, 2, 3, 1)
            .contiguous()
        )

        q_feat_rgb = (
            F.grid_sample(
                feat_rgb,
                q_coord.flip(-1),
                mode="nearest",
                align_corners=False,
            )
            .permute(0, 2, 3, 1)
            .contiguous()
        )

        bs, q = coord.shape[:2]
        rel_cell = cell.clone()
        rel_cell[:, :, 0] *= feat.shape[-2]
        rel_cell = rel_cell[:, :, 0:1].unsqueeze(2)
        meta_inp = torch.cat([rel_coord.reshape(bs, q, 1, -1), rel_cell], dim=-1)
        meta_mix = self.metanet(meta_inp.view(bs * q, -1))

        rel_cell = rel_cell.view(bs * q, 1, -1).repeat(1, ks_2, 1)
        rel_coord = torch.cat([q_feat_rgb, rel_coord], dim=-1)
        preds = self.imnet(
            q_feat.view(bs * q, ks_2, -1),
            rel_coord.view(bs * q, ks_2, -1),
            meta_mix.view(bs * q, -1, ks_2),
            rel_cell,
        ).view(
            bs, q, ks_2, -1
        )  # [N, q_sample, ks^2, 3]

        ret = (preds * q_kernel).sum(dim=-2)

        return ret

    def forward(self, inp, coord, cell):
        self.inp = inp
        self.gen_feat(inp)
        return self.query_rgb(coord, cell)
