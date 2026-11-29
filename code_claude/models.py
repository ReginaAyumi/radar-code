"""models.py - PyTorch re-implementation of the five models in Larrat & Sales (2025).

Input of every model: (batch, time, channels) float tensor.
Output: raw logits (batch, n_classes). Use nn.CrossEntropyLoss (softmax is inside the loss).

Layer sizes follow the paper's text. Where the paper is silent we add an ASSUMPTION note.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

MODEL_NAMES = ("lstm", "gru", "conv1d", "transformer", "mmt")
# Features each model consumes (see data.build_features)
FEATURE_KIND = {"lstm": "ap", "gru": "ap", "conv1d": "ap", "transformer": "ap", "mmt": "mmt"}
# ASSUMPTION: the paper only states lr=1e-4 for the MMT; the others are common defaults.
DEFAULT_LR = {"lstm": 1e-3, "gru": 1e-3, "conv1d": 1e-3, "transformer": 3e-4, "mmt": 1e-4}


class RNNClassifier(nn.Module):
    """Two stacked recurrent layers (64 -> 32 units) + linear output (paper: LSTM and GRU)."""

    def __init__(self, in_dim: int, n_classes: int, cell: str = "lstm", units=(64, 32)):
        super().__init__()
        rnn = {"lstm": nn.LSTM, "gru": nn.GRU}[cell]
        self.rnn1 = rnn(in_dim, units[0], batch_first=True)
        self.rnn2 = rnn(units[0], units[1], batch_first=True)
        self.fc = nn.Linear(units[1], n_classes)

    def forward(self, x):
        x, _ = self.rnn1(x)
        x, _ = self.rnn2(x)
        return self.fc(x[:, -1])  # last time step (Keras return_sequences=False)


class Conv1DClassifier(nn.Module):
    """Conv1D(64,k=3) -> Conv1D(32,k=3) -> Flatten -> Dense (paper: Conv1D baseline)."""

    def __init__(self, in_dim: int, n_classes: int, seq_len: int, filters=(64, 32), kernel=3):
        super().__init__()
        self.c1 = nn.Conv1d(in_dim, filters[0], kernel)  # 'valid' padding like Keras default
        self.c2 = nn.Conv1d(filters[0], filters[1], kernel)
        flat = filters[1] * (seq_len - 2 * (kernel - 1))
        self.fc = nn.Linear(flat, n_classes)

    def forward(self, x):
        x = x.transpose(1, 2)  # (B,T,C) -> (B,C,T)
        x = F.relu(self.c1(x))
        x = F.relu(self.c2(x))
        return self.fc(x.flatten(1))


class MultiHeadSelfAttention(nn.Module):
    """Keras-style MultiHeadAttention: `heads` heads, each with `key_dim` dims, output projected
    back to the input width. (nn.MultiheadAttention cannot decouple key_dim from the width.)"""

    def __init__(self, dim: int, heads: int = 8, key_dim: int = 128, dropout: float = 0.0):
        super().__init__()
        self.h, self.kd, self.p = heads, key_dim, dropout
        self.q = nn.Linear(dim, heads * key_dim)
        self.k = nn.Linear(dim, heads * key_dim)
        self.v = nn.Linear(dim, heads * key_dim)
        self.o = nn.Linear(heads * key_dim, dim)

    def forward(self, x):
        b, t, _ = x.shape
        split = lambda z: z.view(b, t, self.h, self.kd).transpose(1, 2)  # noqa: E731  (B,h,T,kd)
        out = F.scaled_dot_product_attention(
            split(self.q(x)), split(self.k(x)), split(self.v(x)),
            dropout_p=self.p if self.training else 0.0,
        )
        return self.o(out.transpose(1, 2).reshape(b, t, self.h * self.kd))


class TransformerBaseline(nn.Module):
    """Paper 'Transformer': LayerNorm -> MHA(8 heads, key_dim 128) -> dropout -> BatchNorm ->
    Dense(64) -> softmax.

    ASSUMPTIONS: residual connection around attention; global average pooling over time before
    BatchNorm (the text does not say how the sequence is reduced); ReLU on the 64-unit layer.
    """

    def __init__(self, in_dim: int, n_classes: int, heads=8, key_dim=128, dropout=0.1, residual=True):
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.attn = MultiHeadSelfAttention(in_dim, heads, key_dim, dropout)
        self.drop = nn.Dropout(dropout)
        self.residual = residual
        self.bn = nn.BatchNorm1d(in_dim)
        self.fc1 = nn.Linear(in_dim, 64)
        self.fc2 = nn.Linear(64, n_classes)

    def forward(self, x):
        h = self.norm(x)
        a = self.drop(self.attn(h))
        h = h + a if self.residual else a
        h = self.bn(h.mean(dim=1))  # global average pooling over time
        return self.fc2(F.relu(self.fc1(h)))


class MultimodalTransformer(nn.Module):
    """Paper 'Multimodal Transformer' (MMT). Input = [amplitude | phase | skewness | kurtosis].

    LayerNorm -> MHA(8 heads) -> Dropout(0.2) -> LayerNorm -> GlobalAvgPool ->
    Dense(256)+LeakyReLU -> Dropout(0.3) -> Dense(128)+LeakyReLU -> Dense(n_classes).
    The paper uses L2 regularisation on the dense layers; here it is exposed through
    `l2_parameters()` so train.py can apply weight decay to them only.
    ASSUMPTIONS: residual around attention, key_dim=128, attention dropout 0.1.
    """

    def __init__(self, in_dim: int, n_classes: int, heads=8, key_dim=128, residual=True):
        super().__init__()
        self.norm1 = nn.LayerNorm(in_dim)
        self.attn = MultiHeadSelfAttention(in_dim, heads, key_dim, dropout=0.1)
        self.drop1 = nn.Dropout(0.2)
        self.norm2 = nn.LayerNorm(in_dim)
        self.residual = residual
        self.fc1 = nn.Linear(in_dim, 256)
        self.drop2 = nn.Dropout(0.3)
        self.fc2 = nn.Linear(256, 128)
        self.out = nn.Linear(128, n_classes)

    def l2_parameters(self):
        return list(self.fc1.parameters()) + list(self.fc2.parameters())

    def forward(self, x):
        h = self.norm1(x)
        a = self.drop1(self.attn(h))
        h = self.norm2(h + a if self.residual else a)
        h = h.mean(dim=1)
        h = self.drop2(F.leaky_relu(self.fc1(h), 0.01))
        h = F.leaky_relu(self.fc2(h), 0.01)
        return self.out(h)


def build_model(name: str, in_dim: int, n_classes: int, seq_len: int) -> nn.Module:
    if name in ("lstm", "gru"):
        return RNNClassifier(in_dim, n_classes, cell=name)
    if name == "conv1d":
        return Conv1DClassifier(in_dim, n_classes, seq_len)
    if name == "transformer":
        return TransformerBaseline(in_dim, n_classes)
    if name == "mmt":
        return MultimodalTransformer(in_dim, n_classes)
    raise ValueError(f"unknown model {name!r}; choose from {MODEL_NAMES}")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
