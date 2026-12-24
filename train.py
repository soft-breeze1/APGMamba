"""Train APGMamba on paired underwater image datasets (UIEB or LSUI)."""

import argparse
import os
import random

import numpy as np
import torch
from torch.cuda.amp import autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from losses.joint_loss import JointLoss
from models.APGMamba import APGMamba
from utils.dataset import get_training_data, get_validation_data
from utils.metrics import batch_PSNR, batch_SSIM

os.environ["CUDA_VISIBLE_DEVICES"] = "0"


def get_args():
    parser = argparse.ArgumentParser(description="APGMamba training")
    parser.add_argument("--batchSize", type=int, default=8)
    parser.add_argument("--patchSize", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=800)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--save_weights", type=str, default="./checkpoints/UIEB")
    parser.add_argument("--train_data", type=str, default="./data/UIEB/train")
    parser.add_argument("--val_data", type=str, default="./data/UIEB/valid")
    parser.add_argument("--use_GPU", type=bool, default=True)
    parser.add_argument("--reset_metrics", type=bool, default=True,
                        help="Reset the best PSNR/SSIM stored in the checkpoint.")
    parser.add_argument("--no_ordering", action="store_true",
                        help="Remove the wavelength-ordering prior in PCGMB (same-capacity control).")
    parser.add_argument("--vgg_path", type=str, default="./vgg16-397923af.pth",
                        help="Path to the VGG16 weights.")
    return parser.parse_args()


def _pad_to_multiple(x: torch.Tensor, multiple: int = 32, mode: str = 'reflect'):
    b, c, h, w = x.shape
    pad_h = (multiple - h % multiple) % multiple
    pad_w = (multiple - w % multiple) % multiple
    if pad_h == 0 and pad_w == 0:
        return x, (0, 0)
    x_pad = torch.nn.functional.pad(x, (0, pad_w, 0, pad_h), mode=mode)
    return x_pad, (pad_h, pad_w)


def print_and_log(logf, s, print_on_screen=True):
    if print_on_screen:
        print(s)
    with open(logf, 'a+', encoding="utf-8") as f:
        f.write(s + '\n')


def get_metrics(preds, targets, crop_border=0):
    """Return mean PSNR and SSIM for [B, C, H, W] tensors in [0, 1]."""
    psnr_val = batch_PSNR(preds, targets, data_range=1.0)
    ssim_val = batch_SSIM(preds, targets, data_range=1.0)
    return psnr_val, ssim_val


if __name__ == '__main__':
    opt = get_args()

    random.seed(100)
    np.random.seed(100)
    torch.manual_seed(100)
    torch.cuda.manual_seed_all(100)

    train_dataset = get_training_data(opt.train_data, {'patch_size': opt.patchSize})
    train_loader = DataLoader(train_dataset, batch_size=opt.batchSize, shuffle=True, num_workers=4, drop_last=False,
                              pin_memory=True)
    val_dataset = get_validation_data(opt.val_data, {'patch_size': opt.patchSize})
    # Validation images have different sizes; use batch_size=1.
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, num_workers=4, drop_last=False,
                            pin_memory=True, persistent_workers=True)

    model = APGMamba(no_ordering=opt.no_ordering)
    # Same loss weights as in the paper.
    criterion = JointLoss(alpha=0.7, beta=0.25, perc_weight=0.05, vgg_path=opt.vgg_path)

    if opt.use_GPU:
        model = model.cuda()
        criterion = criterion.cuda()

    optimizer = AdamW(model.parameters(), lr=opt.lr, betas=(0.9, 0.999), eps=1e-8)
    # 20-epoch linear warmup followed by cosine annealing.
    warmup_epochs = 20
    total_epochs = opt.epochs
    main_epochs = total_epochs - warmup_epochs
    scheduler_warmup = LinearLR(optimizer, start_factor=1e-6 / opt.lr, end_factor=1.0, total_iters=warmup_epochs)
    scheduler_cosine = CosineAnnealingLR(optimizer, T_max=main_epochs, eta_min=1e-6)
    scheduler = SequentialLR(optimizer, schedulers=[scheduler_warmup, scheduler_cosine], milestones=[warmup_epochs])

    save_dir = opt.save_weights
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    log_file = os.path.join(save_dir, 'train_log.txt')

    checkpoint_path = os.path.join(save_dir, 'net_checkpoint.pth')
    if os.path.exists(checkpoint_path):
        ckpt = torch.load(checkpoint_path)
        model.load_state_dict(ckpt['model'])
        optimizer.load_state_dict(ckpt['optimizer'])
        scheduler.load_state_dict(ckpt['scheduler'])
        initial_epoch = ckpt.get('epoch', 0)
        print(f"Resumed from checkpoint at epoch {initial_epoch}")
    else:
        initial_epoch = 0

    # Reset or restore the best metrics.
    if initial_epoch == 0 or opt.reset_metrics:
        best_psnr = 0
        best_ssim = 0
        print("Best metrics reset.")
    else:
        best_psnr = ckpt.get('best_psnr', 0)
        best_ssim = ckpt.get('best_ssim', 0)

    print_and_log(log_file, "Metric evaluation updated.")

    if not os.path.exists(log_file) or initial_epoch == 0:
        with open(log_file, 'w', encoding='utf-8') as f:
            f.write(
                "Epoch,Loss_total,Loss_l1,Loss_ssim,Loss_vgg,PSNR,Best_PSNR,SSIM,Best_SSIM\n")

    for epoch in range(initial_epoch, opt.epochs):
        model.train()
        epoch_loss = 0
        loss_items = {k: 0 for k in ['total', 'l1', 'ssim', 'perc']}
        train_bar = tqdm(train_loader, desc=f'Training Epoch {epoch + 1}', leave=True)
        for i, (target, input_, _) in enumerate(train_bar):
            optimizer.zero_grad()
            if opt.use_GPU:
                input_ = input_.cuda()
                target = target.cuda()
            output = model(input_)
            loss, loss_dict = criterion(output, target)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            for key in ['l1', 'ssim', 'perc']:
                if f'loss_{key}' in loss_dict:
                    loss_items[key] += loss_dict[f'loss_{key}']
            train_bar.set_postfix({
                'loss': f'{epoch_loss / (i + 1):.4f}',
                'L1': f'{loss_items["l1"] / (i + 1):.4f}',
                'SSIM': f'{loss_items["ssim"] / (i + 1):.4f}',
                'VGG': f'{loss_items["perc"] / (i + 1):.4f}',
            })
        scheduler.step()

        # Validation
        model.eval()
        psnr_val_rgb = 0
        ssim_val_rgb = 0
        num_val_batches = len(val_loader)
        val_bar = tqdm(val_loader, desc=f'Validating Epoch {epoch + 1}', leave=False)
        for ii, (target, input_, _) in enumerate(val_bar):
            if opt.use_GPU:
                input_ = input_.cuda()
                target = target.cuda()
            # Pad to a multiple of 32 with reflection (default inference behavior).
            _, _, h, w = input_.shape
            pad_h = (32 - h % 32) % 32
            pad_w = (32 - w % 32) % 32
            if pad_h or pad_w:
                input_ = torch.nn.functional.pad(input_, (0, pad_w, 0, pad_h), mode='reflect')
                target = torch.nn.functional.pad(target, (0, pad_w, 0, pad_h), mode='reflect')
            with torch.no_grad():
                with autocast(enabled=opt.use_GPU):
                    restored = model(input_)
                restored = torch.clamp(restored, 0., 1.).float()
            psnr_batch, ssim_batch = get_metrics(restored, target)
            psnr_val_rgb += psnr_batch
            ssim_val_rgb += ssim_batch
            val_bar.set_postfix({
                'PSNR': f'{psnr_val_rgb / (ii + 1):.2f}',
                'SSIM': f'{ssim_val_rgb / (ii + 1):.4f}',
            })

        epoch_psnr = psnr_val_rgb / num_val_batches
        epoch_ssim = ssim_val_rgb / num_val_batches

        is_best = epoch_psnr > best_psnr
        if is_best:
            best_psnr = epoch_psnr
            # Save the model with the best PSNR so far.
            best_model_path = os.path.join(save_dir, 'net_best_psnr.pth')
            torch.save(model.state_dict(), best_model_path)
            print_and_log(log_file, f">>>> Saved best PSNR model at epoch {epoch + 1}, PSNR={epoch_psnr:.2f}")

        best_ssim = max(best_ssim, epoch_ssim)

        avg_loss = epoch_loss / len(train_loader)
        summary_str = (
            f"Epoch {epoch + 1}: "
            f"Loss:[Total:{avg_loss:.4f}, L1:{loss_items['l1'] / len(train_loader):.4f}, "
            f"SSIM:{loss_items['ssim'] / len(train_loader):.4f}, VGG:{loss_items['perc'] / len(train_loader):.4f}] "
            f"PSNR:{epoch_psnr:.2f} (Best:{best_psnr:.2f}), SSIM:{epoch_ssim:.4f} (Best:{best_ssim:.4f})"
        )
        print_and_log(log_file, summary_str)
        log_line = (
            f"{epoch + 1},{avg_loss:.4f},{loss_items['l1'] / len(train_loader):.4f},{loss_items['ssim'] / len(train_loader):.4f},{loss_items['perc'] / len(train_loader):.4f},"
            f"{epoch_psnr:.2f},{best_psnr:.2f},{epoch_ssim:.4f},{best_ssim:.4f}"
        )
        with open(log_file, 'a+', encoding='utf-8') as f:
            f.write(log_line + "\n")

        checkpoint = {
            'model': model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'scheduler': scheduler.state_dict(),
            'epoch': epoch + 1,
            'best_psnr': best_psnr,
            'best_ssim': best_ssim,
        }
        torch.save(checkpoint, os.path.join(save_dir, 'net_checkpoint.pth'))
