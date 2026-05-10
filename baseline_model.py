from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
from torch import Tensor
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


@dataclass
class EncoderState:
    memory: Tensor
    hidden: Tensor
    cell: Tensor
    source_padding_mask: Tensor


class AdditiveAttention(nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.query = nn.Linear(hidden_size, hidden_size, bias=False)
        self.key = nn.Linear(hidden_size, hidden_size, bias=False)
        self.score = nn.Linear(hidden_size, 1, bias=False)

    def forward(self, decoder_hidden: Tensor, encoder_outputs: Tensor, source_padding_mask: Tensor) -> Tensor:
        query = self.query(decoder_hidden).unsqueeze(1)
        key = self.key(encoder_outputs)
        energy = torch.tanh(query + key)
        scores = self.score(energy).squeeze(-1)
        scores = scores.masked_fill(~source_padding_mask, float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        return torch.bmm(weights.unsqueeze(1), encoder_outputs).squeeze(1)


class Seq2SeqAttentionBaseline(nn.Module):
    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        embedding_dim: int,
        hidden_size: int,
        num_layers: int,
        dropout: float,
        src_pad_idx: int,
    ) -> None:
        super().__init__()
        encoder_dropout = dropout if num_layers > 1 else 0.0
        decoder_dropout = dropout if num_layers > 1 else 0.0

        self.src_pad_idx = src_pad_idx
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.src_embedding = nn.Embedding(src_vocab_size, embedding_dim, padding_idx=src_pad_idx)
        self.tgt_embedding = nn.Embedding(tgt_vocab_size, embedding_dim)
        self.embedding_dropout = nn.Dropout(dropout)

        self.encoder = nn.LSTM(
            embedding_dim,
            hidden_size,
            num_layers=num_layers,
            dropout=encoder_dropout,
            batch_first=True,
            bidirectional=True,
        )
        self.decoder = nn.LSTM(
            embedding_dim + hidden_size,
            hidden_size,
            num_layers=num_layers,
            dropout=decoder_dropout,
            batch_first=True,
        )
        self.attention = AdditiveAttention(hidden_size)
        self.memory_projection = nn.Linear(hidden_size * 2, hidden_size)
        self.hidden_projection = nn.Linear(hidden_size * 2, hidden_size)
        self.cell_projection = nn.Linear(hidden_size * 2, hidden_size)
        self.output_projection = nn.Linear(hidden_size * 2, hidden_size)
        self.generator = nn.Linear(hidden_size, tgt_vocab_size)

    def _combine_directions(self, state: Tensor) -> Tensor:
        state = state.view(self.num_layers, 2, state.shape[1], self.hidden_size)
        combined = torch.cat([state[:, 0], state[:, 1]], dim=-1)
        return combined

    def encode(self, src: Tensor, src_mask: Tensor | None) -> EncoderState:
        if src_mask is None:
            source_padding_mask = src != self.src_pad_idx
        else:
            source_padding_mask = src_mask.squeeze(1).squeeze(1)

        lengths = source_padding_mask.sum(dim=-1).cpu()
        embedded = self.embedding_dropout(self.src_embedding(src))
        packed = pack_padded_sequence(embedded, lengths, batch_first=True, enforce_sorted=False)
        packed_outputs, (hidden, cell) = self.encoder(packed)
        outputs, _ = pad_packed_sequence(packed_outputs, batch_first=True, total_length=src.size(1))

        hidden = self.hidden_projection(self._combine_directions(hidden))
        cell = self.cell_projection(self._combine_directions(cell))

        projected_outputs = torch.tanh(self.memory_projection(outputs))

        return EncoderState(
            memory=projected_outputs,
            hidden=hidden,
            cell=cell,
            source_padding_mask=source_padding_mask,
        )

    def decode(
        self,
        tgt: Tensor,
        encoder_output: EncoderState,
        src_mask: Tensor | None,
        tgt_mask: Tensor | None,
    ) -> Tensor:
        del src_mask, tgt_mask

        embedded = self.embedding_dropout(self.tgt_embedding(tgt))
        hidden = encoder_output.hidden.contiguous()
        cell = encoder_output.cell.contiguous()
        outputs: list[Tensor] = []

        for step in range(embedded.size(1)):
            current_embedding = embedded[:, step : step + 1, :]
            context = self.attention(hidden[-1], encoder_output.memory, encoder_output.source_padding_mask)
            decoder_input = torch.cat([current_embedding, context.unsqueeze(1)], dim=-1)
            decoder_output, (hidden, cell) = self.decoder(decoder_input, (hidden, cell))
            combined = torch.cat([decoder_output.squeeze(1), context], dim=-1)
            outputs.append(torch.tanh(self.output_projection(combined)).unsqueeze(1))

        return torch.cat(outputs, dim=1)

    def project(self, x: Tensor) -> Tensor:
        return self.generator(x)

    def forward(
        self, src: Tensor, tgt: Tensor, src_mask: Tensor | None, tgt_mask: Tensor | None
    ) -> Tensor:
        encoder_output = self.encode(src, src_mask)
        decoder_output = self.decode(tgt, encoder_output, src_mask, tgt_mask)
        return self.project(decoder_output)
