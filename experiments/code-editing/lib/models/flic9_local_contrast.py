"""FLIC9 with local contrast gates at all four encoder fusion sites."""

from torch import cat, nn
from torch.nn import functional as F

from models.flic9 import FrequencyAwareTransFormer9


class LocalContrastGate(nn.Module):
    def __init__(self, channels, width):
        super().__init__()
        self.mix = nn.Conv2d(2 * channels + width, width, 1)
        self.weight = nn.Conv2d(width, channels, 1)

    def forward(self, full, local):
        padded = F.pad(full, (1, 1, 1, 1), mode="replicate")
        mean = F.avg_pool2d(padded, kernel_size=3, stride=1)
        # Subtract the mean of the eight neighbors, excluding the center.
        contrast = (full - mean) * (9.0 / 8.0)
        mixed = self.mix(cat((full, local, contrast), dim=1))
        return self.weight(F.gelu(mixed)).sigmoid()


class LocalContrastFLIC9(FrequencyAwareTransFormer9):
    def __init__(self, detector=None, fusion="local_contrast", **kwargs):
        if fusion != "local_contrast":
            raise ValueError(f"Expected local_contrast fusion, got {fusion}")
        super().__init__(detector=detector, fusion="multiscale", **kwargs)
        for site in (self.g_a[0], *self.g_a.refinements):
            site.gate = LocalContrastGate(site.project.out_channels, site.project.in_channels)

    @classmethod
    def from_state_dict(cls, state_dict, *, detector=None, fusion="local_contrast", **kwargs):
        model = cls(detector=detector, fusion=fusion, **kwargs)
        model.load_state_dict(state_dict)
        return model
