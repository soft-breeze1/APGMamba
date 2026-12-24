"""Joint training loss for APGMamba."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorch_msssim import ssim
from torchvision import models


class VGGPerceptualLoss(nn.Module):
    """Perceptual loss computed on the first 16 layers of VGG16."""

    def __init__(self, vgg_path, resize=True):
        super().__init__()
        vgg = models.vgg16()
        vgg.load_state_dict(torch.load(vgg_path))
        self.features = vgg.features[:16].eval()
        for param in self.features.parameters():
            param.requires_grad = False
        self.resize = resize

    def forward(self, x, y):
        if x.shape[1] != 3:
            # Repeat grayscale inputs to three channels.
            x = x.repeat(1, 3 // x.shape[1], 1, 1)
            y = y.repeat(1, 3 // y.shape[1], 1, 1)
        if self.resize:
            x = F.interpolate(x, size=(224, 224), mode='bilinear', align_corners=False)
            y = F.interpolate(y, size=(224, 224), mode='bilinear', align_corners=False)
        return F.l1_loss(self.features(x), self.features(y))


class JointLoss(nn.Module):
    """L = alpha * L1 + beta * (1 - SSIM) + perc_weight * VGG perceptual loss."""

    def __init__(self, alpha=0.7, beta=0.25, perc_weight=0.05, vgg_path='./vgg16-397923af.pth'):
        super().__init__()
        self.l1 = nn.L1Loss()
        self.alpha = alpha
        self.beta = beta
        self.perc_weight = perc_weight
        self.perceptual = VGGPerceptualLoss(vgg_path)

    def forward(self, output, target):
        loss_l1 = self.l1(output, target)
        # SSIM is in [0, 1] and higher is better, so the loss term is 1 - SSIM.
        loss_ssim = 1 - ssim(output, target, data_range=1.0, size_average=True)
        loss_perc = self.perceptual(output, target)
        loss = self.alpha * loss_l1 + self.beta * loss_ssim + self.perc_weight * loss_perc
        return loss, {
            'loss_l1': loss_l1.item(),
            'loss_ssim': loss_ssim.item(),
            'loss_perc': loss_perc.item()
        }
