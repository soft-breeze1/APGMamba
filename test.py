"""Evaluate APGMamba on paired datasets (PSNR/SSIM) and save the enhanced images."""

import argparse
import os
import time

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from models.APGMamba import APGMamba
from utils.dataset import get_validation_data
from utils.metrics import batch_PSNR, batch_SSIM, getUIQM, uciqe_from_array

parser = argparse.ArgumentParser(description='APGMamba testing')
parser.add_argument('--gpu_mode', type=bool, default=True)
parser.add_argument('--device', type=str, default='cuda:0')
parser.add_argument('--test_dir', type=str, default='./data/UIEB/valid', help='Root directory of the test dataset')
parser.add_argument('--testBatchSize', type=int, default=1, help='Test batch size')
parser.add_argument('--threads', type=int, default=1, help='Number of data loading workers')
parser.add_argument('--model', type=str, default='./pretrained_models/UIEB/uieb_net_best_psnr.pth', help='Pretrained checkpoint')
parser.add_argument('--save_dir', type=str, default='./results/UIEB', help='Output directory')
parser.add_argument('--save_visual', default=True, help='Save enhanced images')
parser.add_argument('--no_ordering', action='store_true',
                    help='Remove the wavelength-ordering prior in PCGMB (same-capacity control)')

opt = parser.parse_args()

device = torch.device(opt.device if opt.gpu_mode and torch.cuda.is_available() else 'cpu')
print(f'Using device: {device}')


def pad_to_multiple(x: torch.Tensor, multiple: int = 32, mode: str = 'reflect'):
    b, c, h, w = x.shape
    pad_h = (multiple - h % multiple) % multiple
    pad_w = (multiple - w % multiple) % multiple
    if pad_h == 0 and pad_w == 0:
        return x, (0, 0)
    x_pad = torch.nn.functional.pad(x, (0, pad_w, 0, pad_h), mode=mode)
    return x_pad, (pad_h, pad_w)


def main():
    os.makedirs(opt.save_dir, exist_ok=True)

    print('===> Loading test dataset')
    test_set = get_validation_data(opt.test_dir, params={})
    test_loader = DataLoader(
        test_set,
        batch_size=opt.testBatchSize,
        shuffle=False,
        num_workers=opt.threads
    )

    print('===> Building model')
    model = APGMamba(no_ordering=opt.no_ordering).to(device)

    if os.path.exists(opt.model):
        checkpoint = torch.load(opt.model, map_location=device)
        if isinstance(checkpoint, dict) and 'model' in checkpoint:
            model.load_state_dict(checkpoint['model'])
        else:
            model.load_state_dict(checkpoint)
        print(f'Loaded model from {opt.model}')
    else:
        raise FileNotFoundError(f"Model file not found: {opt.model}")

    model.eval()
    total_psnr = 0.0
    total_ssim = 0.0
    total_uciqe = 0.0
    total_uiqm = 0.0
    timer = 0.0

    with torch.no_grad():
        for batch_idx, (target, input_, filenames) in enumerate(test_loader):
            input_tensor = input_.to(device)
            target_tensor = target.to(device) if target is not None else None

            # Pad the input to a multiple of 32 with reflection, keeping the original size.
            _, _, H_ori, W_ori = input_tensor.shape
            input_tensor, (pad_h, pad_w) = pad_to_multiple(input_tensor, multiple=32, mode='reflect')
            if target_tensor is not None and (pad_h or pad_w):
                target_tensor = torch.nn.functional.pad(target_tensor, (0, pad_w, 0, pad_h), mode='reflect')

            start = time.time()
            output = model(input_tensor)
            elapsed = time.time() - start
            timer += elapsed

            output = torch.clamp(output, 0.0, 1.0)

            if pad_h or pad_w:
                output = output[:, :, :H_ori, :W_ori]
                if target_tensor is not None:
                    target_tensor = target_tensor[:, :, :H_ori, :W_ori]

            if target_tensor is not None:
                psnr_val = batch_PSNR(output, target_tensor, 1.0)
                ssim_val = batch_SSIM(output, target_tensor, 1.0)
                total_psnr += psnr_val
                total_ssim += ssim_val

            batch_uciqe = 0.0
            batch_uiqm = 0.0
            for idx in range(output.size(0)):
                img = output[idx].cpu().numpy().transpose(1, 2, 0)  # CHW -> HWC
                img = (img * 255.0).clip(0, 255).astype(np.uint8)
                img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                batch_uciqe += uciqe_from_array(img_bgr)
                # UIQM takes RGB uint8 images.
                batch_uiqm += getUIQM(img)

            total_uciqe += batch_uciqe / output.size(0)
            total_uiqm += batch_uiqm / output.size(0)

            if opt.save_visual:
                save_images(output, filenames, opt.save_dir)

            print(f'Processed {batch_idx + 1}/{len(test_loader)} | '
                  f'Time: {elapsed:.4f}s | '
                  f'PSNR: {psnr_val:.2f} | '
                  f'SSIM: {ssim_val:.4f} | '
                  f'UCIQE: {batch_uciqe / output.size(0):.3f} | '
                  f'UIQM: {batch_uiqm / output.size(0):.3f}')

    avg_psnr = total_psnr / len(test_loader)
    avg_ssim = total_ssim / len(test_loader)
    avg_uciqe = total_uciqe / len(test_loader)
    avg_uiqm = total_uiqm / len(test_loader)

    print('\n=== Final Results ===')
    print(f'Total images: {len(test_loader)}')
    print(f'Average PSNR: {avg_psnr:.2f} dB')
    print(f'Average SSIM: {avg_ssim:.4f}')
    print(f'Average UCIQE: {avg_uciqe:.3f}')
    print(f'Average UIQM: {avg_uiqm:.3f}')
    print(f'Average time: {timer / len(test_loader):.4f}s per image')

    results_file = os.path.join(opt.save_dir, 'results_all.txt')
    with open(results_file, 'a') as f:
        f.write(f"Test on {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Total images: {len(test_loader)}\n")
        f.write(f"Average PSNR: {avg_psnr:.2f} dB\n")
        f.write(f"Average SSIM: {avg_ssim:.4f}\n")
        f.write(f"Average UCIQE: {avg_uciqe:.3f}\n")
        f.write(f"Average UIQM: {avg_uiqm:.3f}\n")
        f.write(f"Average time: {timer / len(test_loader):.4f}s per image\n")
        f.write('-' * 40 + '\n')


def save_images(tensor, filenames, save_dir):
    """Save a batch of tensors as PNG images."""
    for idx in range(tensor.size(0)):
        img = tensor[idx].cpu().numpy().transpose(1, 2, 0)
        img = (img * 255).clip(0, 255).astype('uint8')
        # RGB to BGR for OpenCV.
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        base_name = os.path.splitext(os.path.basename(filenames[idx]))[0]
        save_path = os.path.join(save_dir, base_name + '.png')
        cv2.imwrite(save_path, img)


if __name__ == '__main__':
    main()
