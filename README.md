# Continuous Optical Zooming (CVPR 2024) & Continuous Optical Zooming++ (IEEE TPAMI 2026)

> 🎉 **News**: Our journal extension, **"[Continuous Optical Zooming++: A Benchmark for Arbitrary-Scale Image Super-Resolution in Real World](https://doi.org/10.1109/TPAMI.2026.3757142)"**, has been accepted by **IEEE Transactions on Pattern Analysis and Machine Intelligence (TPAMI 2026)**! 🎉
>
> We have released the **LMI+** network architecture (`models/lmi_plus.py`), the **5-patch Quality Evaluator** (`evaluator.py`), and the **patch-based Evaluator-guided training code for E-LMI+** (`train_real_evaluator.py` & `sr-implicit-float-paired-patch`).

## Continuous Optical Zooming Dataset (COZ & COZ+)

Our dataset is available at [COZ - Google Drive](https://drive.google.com/drive/folders/196vQw7Y6aLnoEsRYDV3MOETL7YU9HrDQ).

Supplementary training data for COZ V2 / COZ+ (more data and cleaner alignment) is available at [COZv2_add - Google Drive](https://drive.google.com/file/d/1Fbg67YVdwOpv-T1cWqpAwtrw-b6d5iw4/view?usp=sharing).
<img width="1042" height="519" alt="image" src="https://github.com/user-attachments/assets/d0a2cfc0-956a-4653-a6ac-538035428e94" />

## Methods

Official PyTorch implementation of:
- **LMI** (CVPR 2024): Local Mix Implicit Network for Arbitrary-Scale Image Super-Resolution (`models/lmi.py`).
- **LMI+** (TPAMI 2026): Local Mix Implicit Plus Network equipped with the **Local Implicit Kernel Estimator (LIKE)** (`models/lmi_plus.py`).
- **Evaluator & E-LMI+** (TPAMI 2026): A Siamese 5-patch Quality Evaluator (`evaluator.py`) trained on COZ+ via margin-ranking loss, and patch-based joint training (`train_real_evaluator.py`, `datasets/wrappers.py`) that guides arbitrary-scale SR models toward higher perceptual quality.

#### LMI (CVPR 2024)
<img width="1599" height="755" alt="LMI Framework" src="https://github.com/user-attachments/assets/33082dac-4072-4d78-9408-e359e0f64f02" />

#### LMI+ (IEEE TPAMI 2026)
<img src="assets/lmi_plus.png" alt="LMI+ Framework" width="100%" />

#### Quality Evaluator (IEEE TPAMI 2026)
<img src="assets/evaluator.png" alt="Evaluator Framework" width="100%" />

### Installation

Our code is based on Ubuntu 20.04, PyTorch 1.11.0+, CUDA 11.3+ (NVIDIA RTX 3090 24GB, NVIDIA A40 48GB), and Python 3.8+.
For **LMI+**, **Evaluator**, and **E-LMI+**, please also install `einops` and `lightning`:

```bash
pip install einops lightning
```

### Data Preparation

Download our dataset (COZ / COZ+) and unzip it under `./data/` in the current directory (containing `train_LR`, `test_LR`, and `test_HR`).

---

### Train & Test — LMI (CVPR 2024)

##### **EDSR-Baseline-LMI**

**Train**: `python train_real.py --config configs/train-real/lmi-edsr-baseline.yaml`

**Test**: `python test_real.py --config configs/test/test-RealAbrSR.yaml --model save/LMI-edsr-baseline/epoch-best.pth`

##### **RDN-LMI**

**Train**: `python train_real.py --config configs/train-real/lmi-rdn.yaml`

**Test**: `python test_real.py --config configs/test/test-RealAbrSR.yaml --model save/LMI-rdn/epoch-best.pth`

---

### Train & Test — LMI+ (TPAMI 2026)

##### **EDSR-Baseline-LMI+**

**Train**: `python train_real.py --config configs/train-real/lmi-plus-edsr-baseline.yaml`

**Test**: `python test_real.py --config configs/test/test-RealAbrSR.yaml --model save/_lmi-plus-edsr-baseline/epoch-best0.pth`

##### **RDN-LMI+**

**Train**: `python train_real.py --config configs/train-real/lmi-plus-rdn.yaml`

**Test**: `python test_real.py --config configs/test/test-RealAbrSR.yaml --model save/_lmi-plus-rdn/epoch-best0.pth`

---

### Train & Test — Evaluator & Patch-Based E-LMI+ (TPAMI 2026)

#### 1. Train the 5-Patch Quality Evaluator

Train the Siamese ResNet-50 Evaluator on COZ+ with margin-ranking loss:

```bash
python evaluator.py --data_root ./data/train_LR --resnet resnet50 --name evaluator-resnet50 --gpu 0
```

Checkpoints are saved under `lightning_logs/evaluator-resnet50/checkpoints/`.

#### 2. Patch-Based Joint Training (E-LMI+)

Using the 5-patch sampling wrapper (`sr-implicit-float-paired-patch` in `datasets/wrappers.py`) and the trained Evaluator checkpoint, train **E-LMI+** with $L_{\text{total}} = L_1 + 0.02 L_E$:

##### **EDSR-Baseline-E-LMI+**

```bash
python train_real_evaluator.py \
  --config configs/train-real/e-lmi-plus-edsr-baseline.yaml \
  --evaluator_ckpt lightning_logs/evaluator-resnet50/checkpoints/<best_evaluator>.ckpt \
  --resnet resnet50 \
  --eval_weight 0.02 \
  --gpu 0
```

##### **RDN-E-LMI+**

```bash
python train_real_evaluator.py \
  --config configs/train-real/e-lmi-plus-rdn.yaml \
  --evaluator_ckpt lightning_logs/evaluator-resnet50/checkpoints/<best_evaluator>.ckpt \
  --resnet resnet50 \
  --eval_weight 0.02 \
  --gpu 0
```

**Test**:

```bash
python test_real.py --config configs/test/test-RealAbrSR.yaml --model save/_e-lmi-plus-edsr-baseline/epoch-best0.pth
```

We use NVIDIA RTX 3090 24GB for training, and NVIDIA A40 48GB for testing.

### Pretrained Checkpoints

**[EDSR-Baseline-LMI](https://drive.google.com/file/d/1-18tDJduD3sqYVOBPhu19YnJaHDkOiGr/view?usp=drive_link)**

**[RDN-LMI](https://drive.google.com/file/d/1-1iASRRn604jwgzxOy7NHdjX_EQ7L3L-/view?usp=drive_link)**

### Acknowledgements

This code is built on [LIIF](https://github.com/yinboc/liif) and [LTE](https://github.com/jaewon-lee-b/lte). We thank the authors for sharing their codes.

## Citation

If you find our work useful in your research, please consider citing our papers:

```bibtex
@InProceedings{Fu_2024_CVPR,
    author    = {Fu, Huiyuan and Peng, Fei and Li, Xianwei and Li, Yejun and Wang, Xin and Ma, Huadong},
    title     = {Continuous Optical Zooming: A Benchmark for Arbitrary-Scale Image Super-Resolution in Real World},
    booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
    month     = {June},
    year      = {2024},
    pages     = {3035-3044}
}

@Article{Fu_2026_TPAMI,
    author    = {Fu, Huiyuan and Li, Yejun and Peng, Fei and Huang, Hao and Wang, Xin and Ma, Huadong},
    title     = {Continuous Optical Zooming++: A Benchmark for Arbitrary-Scale Image Super-Resolution in Real World},
    journal   = {IEEE Transactions on Pattern Analysis and Machine Intelligence},
    year      = {2026},
    pages     = {1-18},
    doi       = {10.1109/TPAMI.2026.3757142}
}
```
