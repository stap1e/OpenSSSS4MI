"""Backbone construction for controlled depth vs width comparisons."""
import math

from torch import nn
from models.model import Encoder, Decoder_wtcls

STANDARD = (16, 32, 64, 128, 256)
WIDE = (24, 48, 88, 192, 344)


def normalize(channels, norm):
    if norm == "instance":
        return nn.InstanceNorm3d(channels)
    if norm == "batch":
        return nn.BatchNorm3d(channels)
    if norm == "group":
        return nn.GroupNorm(math.gcd(4, channels), channels)
    raise ValueError(norm)


def replace_norm(module, norm):
    for name, child in module.named_children():
        if isinstance(child, (nn.InstanceNorm3d, nn.BatchNorm3d)):
            setattr(module, name, normalize(child.num_features, norm))
        else:
            replace_norm(child, norm)


class Body(nn.Module):
    """Original U-Net, without its classifier. No cached tensors across passes."""
    def __init__(self, channels, widths, classes, norm):
        super().__init__()
        params = dict(in_chns=channels, feature_chns=widths,
                      class_num=classes, is_batchnorm=True)
        self.encoder = Encoder(params)
        self.decoder = Decoder_wtcls(params)
        if norm != "instance":
            replace_norm(self, norm)

    def decode(self, pyramid):
        out = self.decoder(pyramid)
        # Legacy decoder keeps full-volume intermediate activations for probes.
        self.decoder.center = None
        for level in range(1, 5):
            getattr(self.decoder, f"up_concat{level}").deep = None
        return out

    def forward(self, x):
        return self.decode(self.encoder(x))
