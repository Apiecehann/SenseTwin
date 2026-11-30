"""The DETR layers ACT's transformer is built from, written out rather than imported.

A stock ``torch.nn.Transformer`` cannot express what ACT needs: a positional embedding added to the queries as well
as to the keys, a cross-attention memory built from a concatenation of tokens, and the intermediate decoder outputs
every one of which is supervised. The network that arranges these two stacks around the encoders is
:mod:`policy.act_network`.
"""

from __future__ import annotations

import copy
import math

import torch
import torch.nn.functional as F
from torch import nn

from sensetwin.learning.policies.act_config import ACTConfig


# ---------------------------------------------------------------------------- the transformer


def _sinusoid_table(length: int, width: int) -> torch.Tensor:
    """Returns DETR's fixed sine position table.

    Args:
        length: Number of positions [-].
        width: Embedding width [-]; must be even.

    Returns:
        ``(1, length, width)`` float32, the standard ``sin``/``cos`` of a geometric frequency ladder.
    """
    position = torch.arange(length, dtype=torch.float32).unsqueeze(1)
    frequency = torch.exp(torch.arange(0, width, 2, dtype=torch.float32) * (-math.log(10000.0) / width))
    table = torch.zeros(length, width)
    table[:, 0::2] = torch.sin(position * frequency)
    table[:, 1::2] = torch.cos(position * frequency)
    return table.unsqueeze(0)


class _EncoderLayer(nn.Module):
    """One transformer encoder layer, with the positional embedding added to the queries and the keys."""

    def __init__(self, config: ACTConfig) -> None:
        super().__init__()
        self.self_attn = nn.MultiheadAttention(
            config.hidden_dim, config.nheads, dropout=config.dropout, batch_first=False
        )
        self.linear1 = nn.Linear(config.hidden_dim, config.dim_feedforward)
        self.linear2 = nn.Linear(config.dim_feedforward, config.hidden_dim)
        self.norm1 = nn.LayerNorm(config.hidden_dim)
        self.norm2 = nn.LayerNorm(config.hidden_dim)
        self.dropout = nn.Dropout(config.dropout)
        self.dropout1 = nn.Dropout(config.dropout)
        self.dropout2 = nn.Dropout(config.dropout)
        self.pre_norm = bool(config.pre_norm)

    def forward(
        self, src: torch.Tensor, pos: torch.Tensor | None = None, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Returns the layer's output.

        Args:
            src: ``(sequence, batch, hidden)``.
            pos: ``(sequence, 1, hidden)`` positional embedding, or ``None``.
            mask: ``(batch, sequence)`` bool, true where a position is padding.

        Returns:
            The same shape as ``src``.
        """
        if self.pre_norm:
            normed = self.norm1(src)
            attended = self._attend(normed, pos, mask)
            src = src + self.dropout1(attended)
            src = src + self.dropout2(self._feed_forward(self.norm2(src)))
            return src
        attended = self._attend(src, pos, mask)
        src = self.norm1(src + self.dropout1(attended))
        return self.norm2(src + self.dropout2(self._feed_forward(src)))

    def _attend(self, src: torch.Tensor, pos: torch.Tensor | None, mask: torch.Tensor | None) -> torch.Tensor:
        """Returns the self-attention of ``src`` with the position added to the queries and the keys."""
        query = src if pos is None else src + pos
        return self.self_attn(query, query, value=src, key_padding_mask=mask)[0]

    def _feed_forward(self, src: torch.Tensor) -> torch.Tensor:
        """Returns the layer's feed-forward half."""
        return self.linear2(self.dropout(F.relu(self.linear1(src))))


class _DecoderLayer(nn.Module):
    """One transformer decoder layer: self-attention over the queries, then cross-attention to the memory."""

    def __init__(self, config: ACTConfig) -> None:
        super().__init__()
        self.self_attn = nn.MultiheadAttention(
            config.hidden_dim, config.nheads, dropout=config.dropout, batch_first=False
        )
        self.cross_attn = nn.MultiheadAttention(
            config.hidden_dim, config.nheads, dropout=config.dropout, batch_first=False
        )
        self.linear1 = nn.Linear(config.hidden_dim, config.dim_feedforward)
        self.linear2 = nn.Linear(config.dim_feedforward, config.hidden_dim)
        self.norm1 = nn.LayerNorm(config.hidden_dim)
        self.norm2 = nn.LayerNorm(config.hidden_dim)
        self.norm3 = nn.LayerNorm(config.hidden_dim)
        self.dropout = nn.Dropout(config.dropout)
        self.dropout1 = nn.Dropout(config.dropout)
        self.dropout2 = nn.Dropout(config.dropout)
        self.dropout3 = nn.Dropout(config.dropout)
        self.pre_norm = bool(config.pre_norm)
        self.capture_attention = False
        """Whether this layer keeps its cross-attention weights [-].

        Off by default and off in training: the weights are one number per head per query per memory token, which for
        this model is ``nheads x chunk x (2 + cells)`` — more than everything else the layer computes. A run that records
        them turns them on (`runtime.diagnostics`), and a layer that is not asked keeps the weights it was always
        computing and discarding.
        """
        self.last_cross_attention: torch.Tensor | None = None
        """The last cross-attention weights, ``(batch, heads, queries, tokens)``, or ``None`` before one is captured."""

    def forward(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        pos: torch.Tensor | None = None,
        query_pos: torch.Tensor | None = None,
        memory_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Returns the layer's output.

        Args:
            tgt: ``(queries, batch, hidden)``.
            memory: ``(tokens, batch, hidden)`` the cross-attention reads.
            pos: ``(tokens, 1, hidden)`` positional embedding of the memory.
            query_pos: ``(queries, 1, hidden)`` of the queries.
            memory_mask: ``(batch, tokens)`` bool, true where a memory position is padding.

        Returns:
            The same shape as ``tgt``.
        """
        if self.pre_norm:
            normed = self.norm1(tgt)
            tgt = tgt + self.dropout1(self._self_attend(normed, query_pos))
            normed = self.norm2(tgt)
            tgt = tgt + self.dropout2(self._cross_attend(normed, memory, pos, query_pos, memory_mask))
            return tgt + self.dropout3(self._feed_forward(self.norm3(tgt)))
        tgt = self.norm1(tgt + self.dropout1(self._self_attend(tgt, query_pos)))
        tgt = self.norm2(tgt + self.dropout2(self._cross_attend(tgt, memory, pos, query_pos, memory_mask)))
        return self.norm3(tgt + self.dropout3(self._feed_forward(tgt)))

    def _self_attend(self, tgt: torch.Tensor, query_pos: torch.Tensor | None) -> torch.Tensor:
        """Returns the queries' attention over themselves."""
        query = tgt if query_pos is None else tgt + query_pos
        return self.self_attn(query, query, value=tgt)[0]

    def _cross_attend(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        pos: torch.Tensor | None,
        query_pos: torch.Tensor | None,
        memory_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        """Returns the queries' attention over the memory, keeping the weights when asked.

        ``average_attn_weights=False`` is what makes a per-head weight available; it changes what the call *returns* and
        not what it computes, because the default averages the heads after reading them either way. So a layer that is
        capturing is doing the same arithmetic as one that is not — which is what lets a recorded share be compared with
        a run that recorded nothing.
        """
        query = tgt if query_pos is None else tgt + query_pos
        key = memory if pos is None else memory + pos
        if not self.capture_attention:
            return self.cross_attn(query, key, value=memory, key_padding_mask=memory_mask)[0]
        attended, weights = self.cross_attn(
            query, key, value=memory, key_padding_mask=memory_mask, need_weights=True, average_attn_weights=False
        )
        self.last_cross_attention = weights.detach()
        return attended

    def _feed_forward(self, tgt: torch.Tensor) -> torch.Tensor:
        """Returns the layer's feed-forward half."""
        return self.linear2(self.dropout(F.relu(self.linear1(tgt))))


class _Encoder(nn.Module):
    """A stack of encoder layers, each with its own copy of the weights."""

    def __init__(self, config: ACTConfig) -> None:
        super().__init__()
        layer = _EncoderLayer(config)
        self.layers = nn.ModuleList([copy.deepcopy(layer) for _ in range(config.encoder_layers)])

    def forward(
        self, src: torch.Tensor, pos: torch.Tensor | None = None, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Returns the stack's output.

        Args:
            src: ``(sequence, batch, hidden)``.
            pos: Positional embedding, or ``None``.
            mask: Padding mask, or ``None``.

        Returns:
            The same shape as ``src``.
        """
        out = src
        for layer in self.layers:
            out = layer(out, pos=pos, mask=mask)
        return out


class _Decoder(nn.Module):
    """A stack of decoder layers that keeps every layer's output, because ACT supervises all of them."""

    def __init__(self, config: ACTConfig) -> None:
        super().__init__()
        layer = _DecoderLayer(config)
        self.layers = nn.ModuleList([copy.deepcopy(layer) for _ in range(config.decoder_layers)])
        self.norm = nn.LayerNorm(config.hidden_dim)

    @property
    def capture_attention(self) -> bool:
        """Whether every layer keeps its cross-attention weights [-]. """
        return bool(self.layers) and bool(self.layers[0].capture_attention)

    @capture_attention.setter
    def capture_attention(self, enabled: bool) -> None:
        for layer in self.layers:
            layer.capture_attention = bool(enabled)
            if not enabled:
                layer.last_cross_attention = None

    def cross_attention(self) -> torch.Tensor | None:
        """Returns the layer mean of the captured cross-attention weights.

        Averaged over the layers rather than taken from the last one: every layer's output is supervised in ACT
        (``forward`` keeps them all), so the stack has no single decision layer to attribute the plan to, and the mean is
        what an analysis can compare across two checkpoints of different depth.

        Returns:
            ``(batch, heads, queries, tokens)``, or ``None`` when nothing has been captured.
        """
        captured = [layer.last_cross_attention for layer in self.layers if layer.last_cross_attention is not None]
        if not captured:
            return None
        return torch.stack(captured).mean(dim=0)

    def forward(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        pos: torch.Tensor | None = None,
        query_pos: torch.Tensor | None = None,
        memory_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Returns every layer's normalised output.

        Args:
            tgt: ``(queries, batch, hidden)``.
            memory: ``(tokens, batch, hidden)``.
            pos: Positional embedding of the memory.
            query_pos: Of the queries.
            memory_mask: Padding mask of the memory.

        Returns:
            ``(layers, queries, batch, hidden)``; the last layer's entry is the model's answer.
        """
        out = tgt
        intermediate: list[torch.Tensor] = []
        for layer in self.layers:
            out = layer(out, memory, pos=pos, query_pos=query_pos, memory_mask=memory_mask)
            # Each layer's output is normalised as it is kept, so the auxiliary predictions and the model's own answer
            # are read in the same space; the last entry is therefore both the stack's decision and an intermediate.
            intermediate.append(self.norm(out))
        return torch.stack(intermediate)


class _Transformer(nn.Module):
    """ACT's two transformer stacks: the one that reads the tokens the decoder attends to, and the decoder."""

    def __init__(self, config: ACTConfig) -> None:
        super().__init__()
        self.encoder = _Encoder(config)
        self.decoder = _Decoder(config)
        self.hidden_dim = int(config.hidden_dim)
        for parameter in self.parameters():
            if parameter.dim() > 1:
                nn.init.xavier_uniform_(parameter)
