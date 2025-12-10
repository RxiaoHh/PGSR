#
# PatchGAN Discriminator for 3DGS Adversarial Training
# Based on the idea from AMP paper and user's innovation
#

import torch
import torch.nn as nn
import torch.nn.functional as F


class PatchGANDiscriminator(nn.Module):
    """
    PatchGAN Discriminator for RGB images.
    This discriminator operates on patches of the image to distinguish
    between real and rendered RGB images.
    
    Architecture:
    - Input: RGB image (3 channels)
    - Output: Patch-level predictions (real/fake probabilities)
    """
    
    def __init__(self, input_channels=3, ndf=64, n_layers=3):
        """
        Args:
            input_channels: Number of input channels (3 for RGB)
            ndf: Number of discriminator filters in first conv layer
            n_layers: Number of layers in the discriminator
        """
        super(PatchGANDiscriminator, self).__init__()
        
        # Build the discriminator layers
        sequence = [
            nn.Conv2d(input_channels, ndf, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, True)
        ]
        
        nf_mult = 1
        nf_mult_prev = 1
        for n in range(1, n_layers):
            nf_mult_prev = nf_mult
            nf_mult = min(2 ** n, 8)
            sequence += [
                nn.Conv2d(ndf * nf_mult_prev, ndf * nf_mult, 
                         kernel_size=4, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(ndf * nf_mult),
                nn.LeakyReLU(0.2, True)
            ]
        
        nf_mult_prev = nf_mult
        nf_mult = min(2 ** n_layers, 8)
        sequence += [
            nn.Conv2d(ndf * nf_mult_prev, ndf * nf_mult,
                     kernel_size=4, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(ndf * nf_mult),
            nn.LeakyReLU(0.2, True)
        ]
        
        # Output layer: patch-level prediction
        sequence += [nn.Conv2d(ndf * nf_mult, 1, kernel_size=4, stride=1, padding=1)]
        
        self.model = nn.Sequential(*sequence)
        
    def forward(self, input):
        """
        Forward pass of the discriminator.
        
        Args:
            input: RGB image tensor of shape (B, 3, H, W)
            
        Returns:
            Patch-level predictions of shape (B, 1, H', W')
        """
        return self.model(input)
    
    def predict_real(self, real_images):
        """
        Predict on real images.
        
        Args:
            real_images: Real RGB images (B, 3, H, W)
            
        Returns:
            Predictions for real images
        """
        return self.forward(real_images)
    
    def predict_fake(self, fake_images):
        """
        Predict on fake (rendered) images.
        
        Args:
            fake_images: Rendered RGB images (B, 3, H, W)
            
        Returns:
            Predictions for fake images
        """
        return self.forward(fake_images)


def discriminator_loss(real_pred, fake_pred, loss_type='lsgan'):
    """
    Compute discriminator loss.
    
    Args:
        real_pred: Discriminator predictions on real images
        fake_pred: Discriminator predictions on fake images
        loss_type: Type of GAN loss ('lsgan' or 'vanilla')
        
    Returns:
        Total discriminator loss
    """
    if loss_type == 'lsgan':
        # Least Squares GAN loss
        real_loss = torch.mean((real_pred - 1.0) ** 2)
        fake_loss = torch.mean(fake_pred ** 2)
    elif loss_type == 'vanilla':
        # Vanilla GAN loss (non-saturating)
        real_loss = F.binary_cross_entropy_with_logits(
            real_pred, torch.ones_like(real_pred))
        fake_loss = F.binary_cross_entropy_with_logits(
            fake_pred, torch.zeros_like(fake_pred))
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")
    
    return (real_loss + fake_loss) * 0.5


def generator_loss(fake_pred, loss_type='lsgan'):
    """
    Compute generator (3DGS) adversarial loss.
    
    Args:
        fake_pred: Discriminator predictions on fake (rendered) images
        loss_type: Type of GAN loss ('lsgan' or 'vanilla')
        
    Returns:
        Generator adversarial loss
    """
    if loss_type == 'lsgan':
        # Least Squares GAN loss
        return torch.mean((fake_pred - 1.0) ** 2)
    elif loss_type == 'vanilla':
        # Vanilla GAN loss (non-saturating)
        return F.binary_cross_entropy_with_logits(
            fake_pred, torch.ones_like(fake_pred))
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")
