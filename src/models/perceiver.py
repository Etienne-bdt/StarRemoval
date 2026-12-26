"""
Define all perceiver components here: input adapter, encoder, decoder, output adapter.
No prior is needed: inpainting is a single deterministic forward pass.
"""

import torch
from torch import nn
from transformers import PerceiverConfig, PerceiverModel
from transformers.models.perceiver.modeling_perceiver import PerceiverBasicDecoder


class StarInpainter(nn.Module):
    def __init__(self, config, token_dim=66, query_dim=64):
        super().__init__()
        d = config.d_model
        self.input_adapter = nn.Linear(token_dim, d)
        self.query_adapter = nn.Linear(query_dim, d)
        self.encoder = PerceiverModel(config)      # latents + self-attention
        self.decoder = PerceiverBasicDecoder(
            config,
            output_num_channels=1,                 # output adapter: mono pixel
            num_channels=d,
            position_encoding_type="none",         # we supply our own queries
            num_heads=config.num_cross_attention_heads,
        )

    def forward(self, tokens, queries):
        """
        tokens:  (B, N, 66), last column is the is_masked flag
        queries: (B, M, 64)
        returns: (B, M) predicted pixel values
        """
        visible = (tokens[..., -1] == 0).long()    # encoder ignores star pixels
        latents = self.encoder(
            self.input_adapter(tokens), attention_mask=visible
        ).last_hidden_state
        return self.decoder(self.query_adapter(queries), z=latents).logits[..., 0]


def build_perceiver_model(config=None):
    """config: dict of PerceiverConfig overrides."""
    defaults = dict(
        d_model=128,
        d_latents=256,
        num_latents=256,
        num_blocks=1,
        num_self_attends_per_block=6,
        num_self_attention_heads=8,
        num_cross_attention_heads=4,
    )
    defaults.update(config or {})
    return StarInpainter(PerceiverConfig(**defaults))