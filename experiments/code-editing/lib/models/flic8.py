import torch
from compressai.layers import ResidualBlockWithStride

from .flic import FrequencyAwareTransFormer
from .flic8_mask import MaskModulation


class MaskConditionedStem(ResidualBlockWithStride):
    """Keep the original FLIC stem weights and condition its output."""

    def __init__(self, original_stem, mask_predictor):
        super().__init__(3, 96, stride=2)
        self.load_state_dict(original_stem.state_dict())
        self.mask_predictor = mask_predictor.requires_grad_(False).eval()
        self.modulation = MaskModulation(96)
        self.mask_mode = "aligned"

    def train(self, mode=True):
        super().train(mode)
        self.mask_predictor.eval()
        return self

    def forward(self, image):
        features = super().forward(image)
        if self.mask_mode == "bypass":
            return features
        with torch.no_grad():
            mask = self.mask_predictor(image)
            if self.mask_mode == "shifted":
                mask = mask.roll((image.shape[-2] // 2, image.shape[-1] // 2), (-2, -1))
            elif self.mask_mode != "aligned":
                raise ValueError(f"Unknown mask mode: {self.mask_mode}")
        return self.modulation(features, mask)


class FrequencyAwareTransFormer8(FrequencyAwareTransFormer):
    """Original FLIC with a frozen mask predictor in the analysis transform."""

    def __init__(self, mask_predictor, **kwargs):
        super().__init__(**kwargs)
        self.g_a[0] = MaskConditionedStem(self.g_a[0], mask_predictor)

    def load_flic_weights(self, state_dict):
        # Require the complete original codec; preserve only the new branch.
        branch = ("g_a.0.mask_predictor.", "g_a.0.modulation.")
        state = {k[7:] if k.startswith("module.") else k: v
                 for k, v in state_dict.items()}
        if any(key.startswith(branch) for key in state):
            raise ValueError("Expected an original FLIC checkpoint")
        state.update({k: v for k, v in self.state_dict().items() if k.startswith(branch)})
        self.load_state_dict(state, strict=True)

    @classmethod
    def from_state_dict(cls, state_dict, *, mask_predictor, **kwargs):
        net = cls(mask_predictor, **kwargs)
        net.load_state_dict(state_dict, strict=True)
        return net
