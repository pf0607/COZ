import argparse
import os
import random
import shutil

from einops import rearrange
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from torch.optim.lr_scheduler import MultiStepLR
from torch.utils.data import Dataset, DataLoader
import torchvision
from torchvision import transforms
import lightning.pytorch as pl
from lightning.pytorch import loggers as pl_loggers
from lightning.pytorch.callbacks import ModelCheckpoint


class EvaluatorDataset(Dataset):
    def __init__(self, root_path, augmentation, repeat=1):
        super().__init__()

        self.repeat = repeat
        self.augmentation = transforms.Compose(augmentation)

        self.files = []
        filename_list = []
        dirnames = sorted(os.listdir(root_path))

        for dirname in dirnames:
            dir_path = os.path.join(root_path, dirname)
            if not os.path.isdir(dir_path):
                continue
            file_list = sorted([os.path.join(dirname, filename) for filename in os.listdir(dir_path)])
            if file_list:
                filename_list.append(file_list)

        for filenames in filename_list:
            files = [os.path.join(root_path, filename) for filename in filenames]
            self.files.append(files)

        state = random.getstate()
        random.seed(42)
        train_idx = set(random.sample(range(len(self.files)), int(len(self.files) * 0.9)))
        random.setstate(state)

        self.train_ls = []
        self.test_ls = []

        for i, item in enumerate(self.files):
            if i in train_idx:
                self.train_ls.append(item)
            else:
                self.test_ls.append(item)

    def get_test_ls(self):
        return self.test_ls

    def __len__(self):
        return len(self.train_ls) * self.repeat


def random_crop_patches(image_tensor, patch_size=48):
    """
    Crop 5 mini-patches (center + 4 random quadrant corners) of size patch_size x patch_size
    and compute geometric prior features (height/width ratios and relative offsets).

    Args:
        image_tensor: [C, H, W] image tensor
        patch_size: mini-patch size to crop (default: 48)

    Returns:
        patches: tensor of shape [5, C, patch_size, patch_size]
        prior: tensor of shape [10]
    """
    _, h, w = image_tensor.shape

    x_grid = torch.linspace(-1, 1, w)
    y_grid = torch.linspace(-1, 1, h)
    center_x, center_y = x_grid[w // 2], y_grid[h // 2]

    center_patch = image_tensor[
        :,
        h // 2 - patch_size // 2 : h // 2 + patch_size // 2,
        w // 2 - patch_size // 2 : w // 2 + patch_size // 2,
    ]
    patches = [center_patch]

    prior = [h / patch_size, w / patch_size]

    quadrants = {
        "top_left": (0, 0, (w - patch_size) // 2, (h - patch_size) // 2),
        "bottom_left": (0, (h - patch_size) // 2, (w - patch_size) // 2, h - patch_size),
        "top_right": ((w - patch_size) // 2, 0, w - patch_size, (h - patch_size) // 2),
        "bottom_right": ((w - patch_size) // 2, (h - patch_size) // 2, w - patch_size, h - patch_size),
    }

    for _, (x1, y1, x2, y2) in quadrants.items():
        crop_x = torch.randint(x1, max(x1 + 1, x2), (1,)).item()
        crop_y = torch.randint(y1, max(y1 + 1, y2), (1,)).item()
        patch = image_tensor[:, crop_y : crop_y + patch_size, crop_x : crop_x + patch_size]
        patches.append(patch)

        patch_center_x = x_grid[crop_x + patch_size // 2]
        patch_center_y = y_grid[crop_y + patch_size // 2]

        dx = patch_center_x - center_x
        dy = patch_center_y - center_y
        prior.extend((dx.item(), dy.item()))

    return torch.stack(patches), torch.tensor(prior, dtype=torch.float32)


class EvaluatorDatasetMultiPatch(EvaluatorDataset):
    def __init__(self, root_path, augmentation, repeat=1, patch_size=48):
        super().__init__(root_path, augmentation, repeat=repeat)
        self.patch_size = patch_size

    def __getitem__(self, idx):
        x = self.train_ls[idx % len(self.train_ls)]
        x0, x1 = random.sample(x, 2)

        hr, lr = Image.open(x0).convert('RGB'), Image.open(x1).convert('RGB')

        if hr.size[0] < lr.size[0]:
            hr, lr = lr, hr

        # hr has higher resolution (smaller magnification scale) than lr
        s = hr.size[0] / lr.size[0]

        w_lr = random.randint(64, 172)
        w, h = lr.size
        x0 = random.randint(0, w - w_lr)
        y0 = random.randint(0, h - w_lr)

        lr = lr.crop([x0, y0, x0 + w_lr, y0 + w_lr])

        w_hr = round(w_lr * s)
        x1 = round(x0 * s)
        y1 = round(y0 * s)

        # Randomly crop a patch from the corresponding HR region
        x1 = random.randint(x1, x1 + w_hr - w_lr)
        y1 = random.randint(y1, y1 + w_hr - w_lr)

        hr = hr.crop([x1, y1, x1 + w_lr, y1 + w_lr])

        label = -1.0
        if random.uniform(0, 1) > 0.5:
            hr, lr = lr, hr
            label = 1.0

        img1, p1 = random_crop_patches(self.augmentation(hr), patch_size=self.patch_size)
        img2, p2 = random_crop_patches(self.augmentation(lr), patch_size=self.patch_size)
        return img1, p1, img2, p2, label


class EvaluatorDatasetMultiPatchTest(Dataset):
    def __init__(self, test_ls, repeat=1, patch_size=48):
        super().__init__()
        self.repeat = repeat
        self.test_ls = test_ls
        self.patch_size = patch_size

        normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        self.augmentation = transforms.Compose(
            [
                transforms.ToTensor(),
                normalize,
            ]
        )

    def __len__(self):
        return len(self.test_ls) * self.repeat

    def __getitem__(self, idx):
        x = self.test_ls[idx % len(self.test_ls)]

        sample_num = min(48, len(x))
        x = random.sample(x, sample_num)
        label = [float(os.path.split(i)[1].rsplit(".", 1)[0]) for i in x]

        x = [Image.open(i).convert('RGB') for i in x]
        p = [None] * sample_num

        min_idx = 0
        for i in range(1, len(x)):
            if x[i].size[0] < x[min_idx].size[0]:
                min_idx = i

        w_lr = random.randint(64, 172)
        w, h = x[min_idx].size
        x0 = random.randint(0, w - w_lr)
        y0 = random.randint(0, h - w_lr)

        for i in range(len(x)):
            if i == min_idx:
                continue

            s = x[i].size[0] / x[min_idx].size[0]

            w_hr = round(w_lr * s)
            x1 = round(x0 * s)
            y1 = round(y0 * s)

            x1 = random.randint(x1, x1 + w_hr - w_lr)
            y1 = random.randint(y1, y1 + w_hr - w_lr)

            x[i] = x[i].crop([x1, y1, x1 + w_lr, y1 + w_lr])
            x[i], p[i] = random_crop_patches(self.augmentation(x[i]), patch_size=self.patch_size)

        x[min_idx] = x[min_idx].crop([x0, y0, x0 + w_lr, y0 + w_lr])
        x[min_idx], p[min_idx] = random_crop_patches(
            self.augmentation(x[min_idx]), patch_size=self.patch_size
        )
        return torch.stack(x), torch.stack(p), torch.tensor(label, dtype=torch.float32)


def cal_srocc(gt_scores, pred_scores):
    gt_ranks = gt_scores.argsort().argsort().float()
    pred_ranks = pred_scores.argsort().argsort().float()

    d = gt_ranks - pred_ranks
    d_squared = d ** 2
    n = gt_scores.numel()

    srocc_value = 1 - (6 * torch.sum(d_squared)) / (n * (n ** 2 - 1))
    return srocc_value


class Evaluator(pl.LightningModule):
    """Siamese 5-patch Quality Evaluator trained with margin-ranking loss."""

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
        self.learning_rate = 1e-4

    def forward(self, x, prior):
        B, P, _, _, _ = x.shape
        x = rearrange(x, 'b p c h w -> (b p) c h w')
        x = self.encoder(x)
        x = rearrange(x, '(b p) s -> b p s', b=B, p=P)

        x = self.weight(prior).unsqueeze(-1) * x
        x = x.sum(dim=1)

        return x

    def configure_optimizers(self):
        optimizer = Adam(self.parameters(), lr=self.learning_rate)
        lr_scheduler = MultiStepLR(optimizer, milestones=[150, 300, 600, 800], gamma=0.5)
        return [optimizer], [lr_scheduler]

    def training_step(self, batch, batch_idx):
        x0, p0, x1, p1, label = batch
        label = label.unsqueeze(1)
        v0 = self.forward(x0, p0).clamp(-5, 5)
        v1 = self.forward(x1, p1).clamp(-5, 5)

        loss = F.margin_ranking_loss(v0, v1, label, margin=0.5)

        self.log("loss", loss)
        return loss

    def validation_step(self, batch, batch_idx):
        x, p, label = batch
        x = x.squeeze(0)
        p = p.squeeze(0)
        label = label.squeeze(0)

        v = self.forward(x, p).squeeze(-1)
        srocc = cal_srocc(label, v)

        self.log("srocc", srocc, prog_bar=True)


def build_resnet_encoder(resnet_name):
    if resnet_name == "resnet50":
        return torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)
    if resnet_name == "resnet34":
        return torchvision.models.resnet34(weights=torchvision.models.ResNet34_Weights.IMAGENET1K_V1)
    if resnet_name == "resnet18":
        return torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
    raise ValueError(f"Unsupported ResNet backbone: {resnet_name}")


def confirm_overwritten_path(path, remove=True):
    basename = os.path.basename(path.rstrip("/"))
    if os.path.exists(path):
        if remove and (basename.startswith("_") or input("{} exists, remove? (y/[n]): ".format(path)) == "y"):
            shutil.rmtree(path)
            os.makedirs(path)
    else:
        os.makedirs(path)


def main(args, model):
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    augmentation = [
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ToTensor(),
        normalize,
    ]

    train_dataset = EvaluatorDatasetMultiPatch(
        args.data_root, augmentation, repeat=20, patch_size=args.patch_size
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
    )

    val_dataset = EvaluatorDatasetMultiPatchTest(
        train_dataset.get_test_ls(), repeat=30, patch_size=args.patch_size
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
    )

    save_path = os.path.join(os.getcwd(), f"lightning_logs/{args.name}")
    confirm_overwritten_path(save_path)
    tb_logger = pl_loggers.TensorBoardLogger(save_dir=os.getcwd(), version=args.name, name="lightning_logs")

    trainer = pl.Trainer(
        max_epochs=args.epochs,
        check_val_every_n_epoch=1,
        enable_checkpointing=True,
        callbacks=[
            ModelCheckpoint(
                save_top_k=100,
                monitor="epoch",
                mode="min",
                every_n_epochs=150,
                save_on_train_epoch_end=True,
                save_last=True,
                filename="checkpoint_{epoch:04d}",
            ),
            ModelCheckpoint(
                monitor="srocc",
                save_on_train_epoch_end=False,
                save_top_k=5,
                mode="max",
                filename="checkpoint_best_{srocc:.4f}_{epoch:04d}",
            ),
        ],
        logger=tb_logger,
    )

    trainer.fit(
        model,
        train_dataloaders=train_loader,
        val_dataloaders=val_loader,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the 5-patch Quality Evaluator on COZ+.")
    parser.add_argument('--data_root', type=str, default='./data/train_LR')
    parser.add_argument('--name', type=str, default=None)
    parser.add_argument('--resnet', type=str, default='resnet50', choices=['resnet18', 'resnet34', 'resnet50'])
    parser.add_argument('--patch_size', type=int, default=48)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--epochs', type=int, default=500)
    parser.add_argument('--num_workers', type=int, default=16)
    parser.add_argument('--gpu', type=str, default='0')
    args = parser.parse_args()

    if args.name is None:
        args.name = f'evaluator-{args.resnet}'

    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu

    encoder = build_resnet_encoder(args.resnet)
    model = Evaluator(encoder, resnet=args.resnet)

    main(args, model)
