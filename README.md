# APGMamba

Code for the paper:

**APGMamba: An Adaptive Physics-Guided Mamba Network for Underwater Image Enhancement in Marine Environments**

## Pretrained models and datasets

The pretrained models (UIEB and LSUI), the datasets, and the prebuilt wheels are available on Baidu Netdisk:

- Link: https://pan.baidu.com/s/16Ovt338BNKeqz_oDzJ4-5Q?pwd=pdhy
- Extraction code: pdhy

The shared folder contains `pretrained_models/`, `data/`, and `installers/`. Put the pretrained weights here:

```
pretrained_models/
├── UIEB/uieb_net_best_psnr.pth
└── LSUI/lsui_net_best_psnr.pth
```

## Installation

Python 3.10 and PyTorch 2.2.0 (CUDA 11.8):

```bash
conda create -n apgmamba python=3.10 -y
conda activate apgmamba
pip install torch==2.2.0 torchvision==0.17.0 torchaudio==2.2.0 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

Then install `causal_conv1d` and `mamba_ssm`. Prebuilt wheels for Python 3.10 + PyTorch 2.2.0 + CUDA 11.8 (Linux x86_64) are provided in the `installers/` folder of the Baidu Netdisk link:

```bash
pip install causal_conv1d-1.5.0.post8+cu11torch2.2cxx11abiFALSE-cp310-cp310-linux_x86_64.whl
pip install mamba_ssm-2.2.4+cu11torch2.2cxx11abiFALSE-cp310-cp310-linux_x86_64.whl
```

These two packages need to match your PyTorch and CUDA versions (we used causal_conv1d 1.5.0.post8 and mamba_ssm 2.2.4). Alternatively, install them from source or PyPI (`pip install causal-conv1d==1.5.0.post8 mamba-ssm==2.2.4`). See `environment.txt` for the full setup commands.

## Data

Datasets should be arranged as paired `input/` and `target/` subfolders:

```
data/
├── UIEB/
│   ├── train/{input,target}     # 800 pairs
│   └── valid/{input,target}     # 90 pairs (T90)
├── LSUI/
│   ├── train/{input,target}     # 3,879 pairs
│   └── valid/{input,target}     # 400 pairs (L400)
├── C60/                         # 60 challenging images from UIEB (no reference)
└── U45/                         # 45 unpaired images
```

C60 and U45 are used for no-reference evaluation (`blind_metrics.py`); use `--test_dir ./data/C60` for C60 and `--test_dir ./data/U45` for U45. For training, the torchvision VGG16 weights (`vgg16-397923af.pth`) are needed in the repo root (or pass the path with `--vgg_path`).

## Training

```bash
CUDA_VISIBLE_DEVICES=0 python train.py \
    --train_data ./data/UIEB/train \
    --val_data ./data/UIEB/valid \
    --save_weights ./checkpoints/UIEB \
    --vgg_path ./vgg16-397923af.pth
```

We train with 256 x 256 patches, batch size 8, AdamW (lr 4e-4) for 800 epochs (20 warmup + 780 cosine). Checkpoints and `train_log.txt` are saved in `--save_weights`.

## Testing

UIEB T90 (PSNR / SSIM):

```bash
python test.py \
    --test_dir ./data/UIEB/valid \
    --model ./pretrained_models/UIEB/uieb_net_best_psnr.pth \
    --save_dir ./results/UIEB
```

LSUI L400:

```bash
python test.py \
    --test_dir ./data/LSUI/valid \
    --model ./pretrained_models/LSUI/lsui_net_best_psnr.pth \
    --save_dir ./results/LSUI
```

U45 / C60 (no-reference metrics: Entropy, UCIQE, UIQM), using the UIEB model:

```bash
python blind_metrics.py \
    --test_dir ./data/U45 \
    --model ./pretrained_models/UIEB/uieb_net_best_psnr.pth \
    --save_dir ./results/U45
```

Inputs are reflection-padded to multiples of 32 and cropped back to the original size after inference. Add `--no_ordering` to train or test the same-capacity control without the wavelength-ordering prior.

## Results

| Dataset | PSNR (dB) | SSIM |
| --- | --- | --- |
| UIEB T90 | 22.19 | 0.9105 |
| LSUI L400 | 26.74 | 0.9042 |

## Citation

If you find this code useful, please cite:

> APGMamba: An Adaptive Physics-Guided Mamba Network for Underwater Image Enhancement in Marine Environments, *Regional Studies in Marine Science*.
