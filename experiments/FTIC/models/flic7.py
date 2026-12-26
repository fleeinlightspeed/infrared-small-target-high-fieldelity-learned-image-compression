import math

import torch

from .flic6 import FrequencyAwareTransFormer6, WaveletPacketBandResPyramid


class LeGall53WaveletPacketPyramid(WaveletPacketBandResPyramid):
    """Three-level wavelet packet analysis with fixed floating-point 5/3 lifting."""

    @staticmethod
    def _lift_last_axis(x):
        even = x[..., ::2]
        odd = x[..., 1::2]
        # Whole-sample reflection supplies the right even and left detail samples.
        next_even = torch.cat((even[..., 1:], even[..., -1:]), dim=-1)
        detail = odd - 0.5 * (even + next_even)
        previous_detail = torch.cat((detail[..., :1], detail[..., :-1]), dim=-1)
        low = even + 0.25 * (previous_detail + detail)
        # Match the Haar branch's low-pass DC gain and high-pass polarity.
        return low * math.sqrt(2.0), detail * (-1.0 / math.sqrt(2.0))

    def _split_bands(self, x):
        height, width = x.shape[-2:]
        if height % 2 or width % 2:
            raise ValueError("Wavelet packet input height and width must be even")

        low, high = self._lift_last_axis(x)
        ll, hl = self._lift_last_axis(low.transpose(-2, -1))
        lh, hh = self._lift_last_axis(high.transpose(-2, -1))
        return tuple(band.transpose(-2, -1) for band in (ll, lh, hl, hh))


class FrequencyAwareTransFormer7(FrequencyAwareTransFormer6):
    """FLIC6 with Le Gall 5/3 in place of Haar in the encoder's wavelet packet branch."""

    wavelet_packet_class = LeGall53WaveletPacketPyramid
