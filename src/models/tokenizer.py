"""
Fourier Embedder for images.
"""

import math
import torch


class FourierEmbedder:
    """
    Sin/cos features with log-spaced periods.
    Output dimension = input_dims * 2 * n_freqs.
    """

    def __init__(self, n_freqs=16, min_period=4.0, max_period=12000.0):
        # max_period is twice the 6000 px width of an APS-C sensor
        periods = torch.logspace(
            math.log10(min_period), math.log10(max_period), n_freqs)
        self.freqs = 2 * math.pi / periods

    def embed(self, coords):
        # coords: (..., K) -> (..., K * 2 * n_freqs)
        angles = coords[..., None].float() * self.freqs.to(coords.device)
        return torch.cat([angles.sin(), angles.cos()], dim=-1).flatten(-2)

class Tokenizer:
    """
    Mono tokenizer: one token per pixel = [position, value, is_masked]
    """

    def __init__(self, n_freqs=16):
        self.embedder = FourierEmbedder(n_freqs, 4.0, 12000.0)

    def tokenize(self, img, mask=None):
        """
        img:  (B, 1, H, W), normalized
        mask: (B, H, W) bool, True = hidden (star)

        Returns tokens (B, H*W, 66) and queries (B, H*W, 64).
        """
        B, C, H, W = img.shape
        assert C == 1, "mono only: reshape color to (B*C, 1, H, W)"
        dev = img.device

        coords = torch.stack(torch.meshgrid(
            torch.arange(H, device=dev), torch.arange(W, device=dev),
            indexing="ij"), dim=-1).view(H * W, 2)
        queries = self.embedder.embed(coords).expand(B, -1, -1)

        if mask is None:
            mask = torch.zeros(B, H, W, dtype=torch.bool, device=dev)
        hidden = mask.reshape(B, H * W, 1)
        value = img.reshape(B, H * W, 1).masked_fill(hidden, 0)

        tokens = torch.cat([queries, value, hidden.to(img.dtype)], dim=-1)
        return tokens, queries