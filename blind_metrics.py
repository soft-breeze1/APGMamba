"""Evaluate APGMamba on unpaired images with no-reference metrics (Entropy, UCIQE, UIQM)."""

import argparse
import os
import time

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from models.APGMamba import APGMamba
from utils.metrics import getUIQM, uciqe_from_array

parser = argparse.ArgumentParser(description='APGMamba blind metrics')
parser.add_argument('--gpu_mode', type=bool, default=True)
parser.add_argument('--device', type=str, default='cuda:0')
parser.add_argument('--test_dir', type=str, default='./data/U45', help='Directory of test images')
parser.add_argument('--testBatchSize', type=int, default=1, help='Test batch size')
parser.add_argument('--threads', type=int, default=1, help='Number of data loading workers')
parser.add_argument('--model', type=str, default='./pretrained_models/UIEB/uieb_net_best_psnr.pth', help='Pretrained checkpoint')
parser.add_argument('--save_dir', type=str, default='./results/U45_blind_metrics', help='Output directory')
parser.add_argument('--save_visual', default=True, help='Save enhanced images')

opt = parser.parse_args()

device = torch.device(opt.device if opt.gpu_mode and torch.cuda.is_available() else 'cpu')
print(f'Using device: {device}')


class TestOnlyDataset(Dataset):
    """Test dataset that only loads input images (no reference images)."""

    def __init__(self, data_dir):
        self.data_dir = data_dir
        self.transform = transforms.Compose([
            transforms.ToTensor(),
        ])
        self.extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.JPG', '.JPEG', '.PNG', '.BMP']

        self.image_files = []
        for f in os.listdir(self.data_dir):
            ext = os.path.splitext(f)[1]
            if ext.lower() in self.extensions:
                self.image_files.append(f)

        if len(self.image_files) == 0:
            raise ValueError(f"No image files found in {data_dir}")

        print(f"Found {len(self.image_files)} test images")

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        filename = self.image_files[idx]
        image_path = os.path.join(self.data_dir, filename)
        img = Image.open(image_path).convert('RGB')
        img_tensor = self.transform(img)
        return img_tensor, image_path


def get_test_data(data_dir):
    return TestOnlyDataset(data_dir)


def pad_to_multiple(x: torch.Tensor, multiple: int = 32, mode: str = 'reflect'):
    b, c, h, w = x.shape
    pad_h = (multiple - h % multiple) % multiple
    pad_w = (multiple - w % multiple) % multiple
    if pad_h == 0 and pad_w == 0:
        return x, (0, 0)
    x_pad = torch.nn.functional.pad(x, (0, pad_w, 0, pad_h), mode=mode)
    return x_pad, (pad_h, pad_w)


def calculate_entropy(img):
    """Mean Shannon entropy over RGB channels (or the single channel of a grayscale image)."""
    if len(img.shape) == 3:
        entropy = 0
        for i in range(img.shape[2]):
            hist = cv2.calcHist([img[:, :, i]], [0], None, [256], [0, 256])
            hist = hist / (img.shape[0] * img.shape[1])
            hist = hist[hist > 0]  # drop zeros to avoid log(0)
            entropy -= np.sum(hist * np.log2(hist))
        entropy /= img.shape[2]
    else:
        hist = cv2.calcHist([img], [0], None, [256], [0, 256])
        hist = hist / (img.shape[0] * img.shape[1])
        hist = hist[hist > 0]
        entropy = -np.sum(hist * np.log2(hist))
    return entropy


def main():
    os.makedirs(opt.save_dir, exist_ok=True)

    print('===> Loading test dataset')
    test_set = get_test_data(opt.test_dir)
    test_loader = DataLoader(
        test_set,
        batch_size=opt.testBatchSize,
        shuffle=False,
        num_workers=opt.threads
    )

    print('===> Building model')
    model = APGMamba().to(device)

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
    total_entropy = 0.0
    total_uciqe = 0.0
    total_uiqm = 0.0
    timer = 0.0

    results_file = os.path.join(opt.save_dir, 'blind_metrics_results.txt')
    with open(results_file, 'w') as f:
        f.write(f"Evaluation on {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"{'Filename':<30} {'Entropy':>10} {'UCIQE':>10} {'UIQM':>10}\n")
        f.write('-' * 64 + '\n')

    with torch.no_grad():
        for batch_idx, (input_tensor, filenames) in enumerate(test_loader):
            input_tensor = input_tensor.to(device)

            # Pad the input to a multiple of 32 with reflection, keeping the original size.
            _, _, H_ori, W_ori = input_tensor.shape
            input_tensor, (pad_h, pad_w) = pad_to_multiple(input_tensor, multiple=32, mode='reflect')

            start = time.time()
            output = model(input_tensor)
            elapsed = time.time() - start
            timer += elapsed

            output = torch.clamp(output, 0.0, 1.0)

            if pad_h or pad_w:
                output = output[:, :, :H_ori, :W_ori]

            batch_entropy = 0.0
            batch_uciqe = 0.0
            batch_uiqm = 0.0

            for idx in range(output.size(0)):
                img = output[idx].cpu().numpy().transpose(1, 2, 0)  # CHW -> HWC
                img = (img * 255.0).clip(0, 255).astype(np.uint8)
                img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

                entropy_val = calculate_entropy(img)
                batch_entropy += entropy_val

                uciqe_val = uciqe_from_array(img_bgr)
                batch_uciqe += uciqe_val

                uiqm_val = getUIQM(img)
                batch_uiqm += uiqm_val

                filename = os.path.basename(filenames[idx])

                with open(results_file, 'a') as f:
                    f.write(f"{filename:<30} {entropy_val:>10.4f} {uciqe_val:>10.4f} {uiqm_val:>10.4f}\n")

            total_entropy += batch_entropy / output.size(0)
            total_uciqe += batch_uciqe / output.size(0)
            total_uiqm += batch_uiqm / output.size(0)

            if opt.save_visual:
                save_images(output, filenames, opt.save_dir)

            print(f'Processed {batch_idx + 1}/{len(test_loader)} | '
                  f'Time: {elapsed:.4f}s | '
                  f'Entropy: {batch_entropy / output.size(0):.4f} | '
                  f'UCIQE: {batch_uciqe / output.size(0):.4f} | '
                  f'UIQM: {batch_uiqm / output.size(0):.4f}')

    avg_entropy = total_entropy / len(test_loader)
    avg_uciqe = total_uciqe / len(test_loader)
    avg_uiqm = total_uiqm / len(test_loader)

    print('\n=== Final Results ===')
    print(f'Total images: {len(test_loader)}')
    print(f'Average Entropy: {avg_entropy:.4f}')
    print(f'Average UCIQE: {avg_uciqe:.4f}')
    print(f'Average UIQM: {avg_uiqm:.4f}')
    print(f'Average time: {timer / len(test_loader):.4f}s per image')

    with open(results_file, 'a') as f:
        f.write('-' * 64 + '\n')
        f.write(f"Total images: {len(test_loader)}\n")
        f.write(f"Average Entropy: {avg_entropy:.4f}\n")
        f.write(f"Average UCIQE: {avg_uciqe:.4f}\n")
        f.write(f"Average UIQM: {avg_uiqm:.4f}\n")
        f.write(f"Average time: {timer / len(test_loader):.4f}s per image\n")
        f.write('-' * 64 + '\n')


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
