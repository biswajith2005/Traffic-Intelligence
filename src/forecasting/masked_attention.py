"""All sensors query, only observed histories supply keys and values."""
import torch
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel


class MaskedAttention(nn.Module):
    def __init__(self, width=64, heads=4, dropout=.1):
        super().__init__()
        self.attention = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(width)

    def forward(self, tokens, observed):
        observed = observed.bool()
        empty = ~observed.any(dim=1)
        memory = tokens.masked_fill(~observed.unsqueeze(-1), 0.)
        # Give empty rows one zero slot for softmax, then discard its entire update.
        blocked = ~observed
        blocked[:, 0] &= ~empty
        with sdpa_kernel(SDPBackend.MATH):
            update, _ = self.attention(tokens, memory, memory, key_padding_mask=blocked,
                                       need_weights=False)
        return self.norm(tokens + update.masked_fill(empty[:, None, None], 0.))
