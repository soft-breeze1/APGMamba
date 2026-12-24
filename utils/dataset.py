"""Dataset and data loaders for paired underwater images."""

import os
import random

import cv2
import numpy as np
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


class RGBDataset(Dataset):
    """Paired RGB dataset for training.

    The data directory should contain input/target subfolders, or folders named
    raw-890/reference-890 in the UIEB layout.
    """

    def __init__(self, data_dir, patch_size=None, augment=True, img_size=256, center_crop_valid=True):
        """
        Args:
            data_dir: Root directory containing the input and target subfolders.
            patch_size: Random crop size used for training (None for validation).
            augment: Apply random rotation and flipping when True.
            img_size: Target image size for validation/testing.
            center_crop_valid: Center-crop validation images instead of resizing.
        """
        self.data_dir = data_dir
        self.patch_size = patch_size
        self.augment = augment
        self.img_size = img_size
        self.center_crop_valid = center_crop_valid

        # Find input/target folders, or the UIEB-style raw-890/reference-890 folders.
        def _resolve_dir(base_dir: str, candidates):
            if not os.path.isdir(base_dir):
                return None
            lower_to_real = {name.lower(): name for name in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, name))}
            for cand in candidates:
                if cand in lower_to_real:
                    return os.path.join(base_dir, lower_to_real[cand])
            return None

        input_candidates = ['input', 'raw-890', 'raw']
        target_candidates = ['target', 'reference-890', 'reference']
        input_candidates = [c.lower() for c in input_candidates]
        target_candidates = [c.lower() for c in target_candidates]

        self.input_dir = _resolve_dir(data_dir, input_candidates)
        self.target_dir = _resolve_dir(data_dir, target_candidates)

        if not (self.input_dir and self.target_dir):
            raise ValueError(f"Missing input/target or raw-890/reference-890 subfolders in {data_dir}")
        self.image_files = self._find_paired_files()

        if self.augment:
            # Training: ToTensor only (crops and augmentations are applied on arrays below).
            self.transform = transforms.Compose([
                transforms.ToTensor(),
            ])
        else:
            # Validation: optional center crop or resize, then ToTensor.
            t = []
            if self.patch_size is not None:
                if self.center_crop_valid:
                    t.append(transforms.CenterCrop(self.patch_size))
                else:
                    t.append(transforms.Resize((self.patch_size, self.patch_size), interpolation=transforms.InterpolationMode.BICUBIC))
            t.append(transforms.ToTensor())
            self.transform = transforms.Compose(t)

        self.angles = [0, 90, 180, 270]
        self.flips = [0, 1, -1]  # 0: horizontal, 1: vertical, -1: both

    def _find_paired_files(self):
        input_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.JPG', '.JPEG', '.PNG', '.BMP']
        target_extensions = input_extensions
        input_files = {os.path.splitext(f)[0] for f in os.listdir(self.input_dir)
                       if os.path.splitext(f)[1].lower() in input_extensions}
        target_files = {os.path.splitext(f)[0] for f in os.listdir(self.target_dir)
                        if os.path.splitext(f)[1].lower() in target_extensions}
        common_files = input_files & target_files
        return list(common_files)

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        filename = self.image_files[idx]
        input_path = os.path.join(self.input_dir, f"{filename}{self._get_extension(self.input_dir, filename)}")
        target_path = os.path.join(self.target_dir, f"{filename}{self._get_extension(self.target_dir, filename)}")
        input_img = Image.open(input_path).convert('RGB')
        target_img = Image.open(target_path).convert('RGB')
        input_np = np.array(input_img)
        target_np = np.array(target_img)

        input_np, target_np = self._make_hw_even(input_np, target_np)

        if self.augment:
            if self.patch_size is not None:
                input_np, target_np = self._random_crop_pair(input_np, target_np, self.patch_size)
            input_np, target_np = self._augment_pair(input_np, target_np)
            input_tensor = self.transform(input_np)
            target_tensor = self.transform(target_np)
        else:
            if self.patch_size is not None:
                if self.center_crop_valid:
                    input_np, target_np = self._center_crop_pair(input_np, target_np, self.patch_size)
                else:
                    input_np = cv2.resize(input_np, (self.patch_size, self.patch_size), interpolation=cv2.INTER_CUBIC)
                    target_np = cv2.resize(target_np, (self.patch_size, self.patch_size), interpolation=cv2.INTER_CUBIC)
            input_pil = Image.fromarray(input_np)
            target_pil = Image.fromarray(target_np)
            input_tensor = self.transform(input_pil)
            target_tensor = self.transform(target_pil)
        return target_tensor, input_tensor, filename

    def _make_hw_even(self, input_img, target_img):
        h, w, _ = input_img.shape
        h_even = h - (h % 2)
        w_even = w - (w % 2)
        input_img = input_img[:h_even, :w_even, :]
        target_img = target_img[:h_even, :w_even, :]
        return input_img, target_img

    def _get_extension(self, dir_path, filename):
        for ext in ['.jpg', '.jpeg', '.png', '.bmp', '.JPG', '.JPEG', '.PNG', '.BMP']:
            if os.path.exists(os.path.join(dir_path, f"{filename}{ext}")):
                return ext
        raise ValueError(f"File not found: {filename} in {dir_path}")

    def _random_crop_pair(self, input_img, target_img, patch_size):
        h, w, _ = input_img.shape
        if h < patch_size or w < patch_size:
            input_img = cv2.resize(input_img, (patch_size, patch_size), interpolation=cv2.INTER_CUBIC)
            target_img = cv2.resize(target_img, (patch_size, patch_size), interpolation=cv2.INTER_CUBIC)
            return input_img, target_img
        i = random.randint(0, h - patch_size)
        j = random.randint(0, w - patch_size)
        input_cropped = input_img[i:i + patch_size, j:j + patch_size, :]
        target_cropped = target_img[i:i + patch_size, j:j + patch_size, :]
        return input_cropped, target_cropped

    def _center_crop_pair(self, input_img, target_img, patch_size):
        h, w, _ = input_img.shape
        if h < patch_size or w < patch_size:
            input_img = cv2.resize(input_img, (patch_size, patch_size), interpolation=cv2.INTER_CUBIC)
            target_img = cv2.resize(target_img, (patch_size, patch_size), interpolation=cv2.INTER_CUBIC)
            return input_img, target_img
        i = (h - patch_size) // 2
        j = (w - patch_size) // 2
        input_cropped = input_img[i:i + patch_size, j:j + patch_size, :]
        target_cropped = target_img[i:i + patch_size, j:j + patch_size, :]
        return input_cropped, target_cropped

    def _augment_pair(self, input_img, target_img):
        angle = random.choice(self.angles)
        if angle != 0:
            input_img = np.rot90(input_img, angle // 90).copy()
            target_img = np.rot90(target_img, angle // 90).copy()
        flip = random.choice(self.flips)
        if flip != -2:
            input_img = cv2.flip(input_img, flip)
            target_img = cv2.flip(target_img, flip)
        return input_img, target_img


class RGBTestDataset(RGBDataset):
    """Validation/test dataset returning (target, input, filename)."""

    def __init__(self, data_dir, patch_size=None, augment=False, pad_to_window=32):
        super().__init__(data_dir, patch_size=patch_size, augment=augment)
        self.pad_to_window = pad_to_window

    def __getitem__(self, idx):
        filename = self.image_files[idx]
        input_path = os.path.join(self.input_dir, f"{filename}{self._get_extension(self.input_dir, filename)}")
        target_path = os.path.join(self.target_dir, f"{filename}{self._get_extension(self.target_dir, filename)}")
        input_img = Image.open(input_path).convert('RGB')
        target_img = Image.open(target_path).convert('RGB')
        input_np = np.array(input_img)
        target_np = np.array(target_img)

        if self.patch_size is not None:
            if self.center_crop_valid:
                input_np, target_np = self._center_crop_pair(input_np, target_np, self.patch_size)
            else:
                input_np = cv2.resize(input_np, (self.patch_size, self.patch_size), interpolation=cv2.INTER_CUBIC)
                target_np = cv2.resize(target_np, (self.patch_size, self.patch_size), interpolation=cv2.INTER_CUBIC)

        input_pil = Image.fromarray(input_np)
        target_pil = Image.fromarray(target_np)

        input_tensor = self.transform(input_pil)
        target_tensor = self.transform(target_pil)

        return target_tensor, input_tensor, filename


def get_training_data(data_dir, params):
    patch_size = params.get('patch_size', 256)
    return RGBDataset(data_dir, patch_size=patch_size, augment=True)


def get_validation_data(data_dir, params=None):
    pad_to_window = 32
    if isinstance(params, dict) and params.get('pad_to_window') is not None:
        pad_to_window = params.get('pad_to_window')
    return RGBTestDataset(data_dir, patch_size=None, augment=False, pad_to_window=pad_to_window)
