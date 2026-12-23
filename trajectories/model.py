"""A GRU and a Transformer read the same history; a small decoder turns both into a path."""

import torch
from torch import nn

from .features import FEATURES, FRAME_SECONDS, HORIZON, WINDOW


class HybridGRUTransformer(nn.Module):
    """Predict displacement (yards) at each of the next HORIZON frames.

    The GRU's last state carries momentum. The Transformer looks across the whole window.
    The network only learns the correction to a constant-velocity path, so an untrained
    model already predicts "keeps running the same way".
    """

    def __init__(self, input_dim=len(FEATURES), hidden_dim=128, layers=2, horizon=HORIZON):
        super().__init__()
        self.embedding = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.position = nn.Parameter(torch.randn(1, WINDOW, hidden_dim) * 0.02)
        encoder = nn.TransformerEncoderLayer(hidden_dim, nhead=4, dim_feedforward=256, dropout=0.1, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder, num_layers=layers)
        self.gru = nn.GRU(hidden_dim, hidden_dim, num_layers=layers, batch_first=True, dropout=0.1)
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, horizon * 2)
        )
        nn.init.zeros_(self.decoder[-1].weight)
        nn.init.zeros_(self.decoder[-1].bias)
        self.horizon = horizon

    def forward(self, x, velocity):
        embedded = self.embedding(x)
        context = self.transformer(embedded + self.position).mean(dim=1)
        momentum = self.gru(embedded)[0][:, -1]
        correction = self.decoder(torch.cat([context, momentum], dim=1)).view(-1, self.horizon, 2)
        return (velocity[:, None] * FRAME_SECONDS + correction * FRAME_SECONDS).cumsum(dim=1)
