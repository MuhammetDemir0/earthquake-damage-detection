"""Siamese U-Net for bi-temporal change detection, with an optional DIP-prior branch (hybrid).

Deep arm  : a shared ImageNet-pretrained encoder (ResNet-34, He et al., 2016) embeds the pre and post
            image; at every scale l the two feature maps are fused as
                g_l = ReLU(BN(Conv1x1([f_pre, f_post, |f_pre - f_post|])))
            (concatenation keeps "what was there", the absolute difference makes change explicit,
            cf. Daudt et al., 2018), and a U-Net decoder (Ronneberger et al., 2015) upsamples g.
Hybrid arm: the standardised DIP change-feature stack (11 channels) goes through a light CNN that
            produces one feature map per encoder scale; it is concatenated into the fusion at every
            scale. The pretrained RGB stem is untouched, so the comparison deep vs. hybrid isolates
            the contribution of the classical features.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from segmentation_models_pytorch.decoders.unet.decoder import UnetDecoder
from segmentation_models_pytorch.encoders import get_encoder


def _cbr(cin: int, cout: int, k: int = 3, s: int = 1) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, k, s, k // 2, bias=False), nn.BatchNorm2d(cout),
                         nn.ReLU(inplace=True))


class DipBranch(nn.Module):
    """Pyramid of DIP-feature embeddings aligned with the encoder strides (1, 2, 4, ..., 32)."""

    def __init__(self, in_ch: int, widths=(16, 16, 32, 32, 64, 64)):
        super().__init__()
        self.stages = nn.ModuleList()
        prev = in_ch
        for i, w in enumerate(widths):
            self.stages.append(nn.Sequential(_cbr(prev, w, 3, 1 if i == 0 else 2), _cbr(w, w)))
            prev = w
        self.out_channels = list(widths)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        outs = []
        for st in self.stages:
            x = st(x)
            outs.append(x)
        return outs


class SiameseUNet(nn.Module):
    def __init__(self, encoder: str = "resnet34", weights: str | None = "imagenet",
                 dip_channels: int = 0, decoder_channels=(256, 128, 64, 32, 16)):
        super().__init__()
        self.encoder = get_encoder(encoder, in_channels=3, depth=5, weights=weights)
        enc_ch = list(self.encoder.out_channels)               # e.g. [3, 64, 64, 128, 256, 512]
        self.dip = DipBranch(dip_channels) if dip_channels else None
        dip_ch = self.dip.out_channels if self.dip else [0] * len(enc_ch)
        self.fuse = nn.ModuleList(
            [nn.Identity()] +  # level 0 is the raw image; the smp decoder ignores it
            [_cbr(3 * c + d, c, k=1) for c, d in zip(enc_ch[1:], dip_ch[1:])])
        self.decoder = UnetDecoder(encoder_channels=enc_ch, decoder_channels=decoder_channels, n_blocks=5)
        self.head = nn.Conv2d(decoder_channels[-1], 1, 3, padding=1)

    def forward(self, pre: torch.Tensor, post: torch.Tensor,
                dip: torch.Tensor | None = None) -> torch.Tensor:
        fa, fb = self.encoder(pre), self.encoder(post)
        fd = self.dip(dip) if self.dip is not None else None
        fused = [fb[0]]
        for lvl in range(1, len(fa)):
            parts = [fa[lvl], fb[lvl], (fa[lvl] - fb[lvl]).abs()]
            if fd is not None:
                parts.append(fd[lvl])
            fused.append(self.fuse[lvl](torch.cat(parts, 1)))
        return self.head(self.decoder(fused))                   # logits (B, 1, H, W)
