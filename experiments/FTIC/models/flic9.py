"""FLIC with a native-resolution target patch branch in the analysis transform."""

import torch
from torch import nn
from compressai.layers import ResidualBlockWithStride

from .flic import FrequencyAwareTransFormer
from .flic9_regions import ContentWeightedFusion, TargetPatchFeatures, TargetScaleFusion


class TargetPatchStem(ResidualBlockWithStride):
    def __init__(self, stem, detector, fusion):
        super().__init__(3, 96, stride=2)
        self.load_state_dict(stem.state_dict())
        self.detector = detector.requires_grad_(False).eval()
        self.patches = TargetPatchFeatures()
        self.project = nn.Conv2d(self.patches.width, 96, 1, bias=False)
        nn.init.zeros_(self.project.weight)
        self.gate = ContentWeightedFusion() if fusion == "cwam" else None

    def train(self, mode=True):
        super().train(mode)
        self.detector.eval()
        return self

    def forward_with_local(self, image):
        full = super().forward(image)
        with torch.no_grad():
            probabilities = self.detector(image)
        local = self.patches(image, probabilities)
        residual = self.project(local)
        if self.gate is not None:
            residual = self.gate(full, local) * residual
        return full + residual, local

    def forward(self, image):
        full, _ = self.forward_with_local(image)
        return full


class MultiscaleTargetAnalysis(nn.Sequential):
    """Keep original g_a parameter names and share the encoder with compress()."""

    def __init__(self, backbone, blocks_per_scale, channels):
        super().__init__(*backbone.children())
        self.blocks_per_scale = blocks_per_scale
        width = self[0].patches.width
        self.refinements = nn.ModuleList(TargetScaleFusion(c, width) for c in channels)

    def forward(self, image):
        full, local = self[0].forward_with_local(image)
        index = 1
        for length, fuse in zip(self.blocks_per_scale, self.refinements):
            for _ in range(length):
                full = self[index](full)
                index += 1
            full, local = fuse(full, local)
        return full


class FrequencyAwareTransFormer9(FrequencyAwareTransFormer):
    def __init__(self, detector=None, fusion="multiscale", **kwargs):
        super().__init__(**kwargs)
        if fusion not in ("base", "add", "cwam", "multiscale"):
            raise ValueError(f"Unknown FLIC9 fusion: {fusion}")
        if fusion != "base":
            if detector is None:
                raise ValueError("FLIC9 target patches require a detector")
            stem_fusion = "cwam" if fusion == "multiscale" else fusion
            self.g_a[0] = TargetPatchStem(self.g_a[0], detector, stem_fusion)
            if fusion == "multiscale":
                lengths = tuple(map(len, (self.m_down1, self.m_down2, self.m_down3)))
                self.g_a = MultiscaleTargetAnalysis(self.g_a, lengths, (144, 256, self.M))

    def load_flic_weights(self, state):
        state = {k[7:] if k.startswith("module.") else k: v for k, v in state.items()}
        prefixes = ("g_a.0.detector.", "g_a.0.patches.", "g_a.0.project.", "g_a.0.gate.",
                    "g_a.refinements.")
        if any(k.startswith(prefixes) for k in state):
            raise ValueError("Expected original FLIC weights")
        state.update({k: v for k, v in self.state_dict().items() if k.startswith(prefixes)})
        self.load_state_dict(state, strict=True)

    def load_state_dict(self, state_dict, strict=True):
        # Integer entropy tables can be empty in official weights and populated
        # in a Stage 2 checkpoint. Resize only those known variable-size buffers.
        tables = {"_quantized_cdf", "_offset", "_cdf_length", "_indexes_table",
                  "_prior_mean", "_prior_scale"}
        for name, buf in self.named_buffers():
            if (name.startswith(("entropy_bottleneck.", "gaussian_conditional."))
                    and name.rsplit(".", 1)[-1] in tables and name in state_dict):
                buf.resize_(state_dict[name].shape)
        if strict:
            return super().load_state_dict(state_dict)
        return super().load_state_dict(state_dict, strict=False)

    @classmethod
    def from_state_dict(cls, state_dict, *, detector=None, fusion=None, **kwargs):
        if fusion is None:
            if any(k.startswith("g_a.refinements.") for k in state_dict):
                fusion = "multiscale"
            elif any(k.startswith("g_a.0.gate.") for k in state_dict):
                fusion = "cwam"
            elif "g_a.0.project.weight" in state_dict:
                fusion = "add"
            else:
                fusion = "base"
        model = cls(detector, fusion, **kwargs)
        model.load_state_dict(state_dict)
        return model
