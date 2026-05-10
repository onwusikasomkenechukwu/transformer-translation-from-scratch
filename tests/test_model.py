from __future__ import annotations

import unittest

import torch

from baseline_model import Seq2SeqAttentionBaseline
from dataset import causal_mask
from model import build_transformer


class TransformerModelTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        self.model = build_transformer(
            src_vocab_size=32,
            tgt_vocab_size=40,
            src_seq_len=12,
            tgt_seq_len=12,
            d_model=16,
            N=2,
            h=4,
            dropout=0.0,
            d_ff=32,
        )
        self.model.eval()

    def test_forward_shape(self) -> None:
        batch_size = 3
        src_len = 7
        tgt_len = 6
        src = torch.randint(0, 32, (batch_size, src_len))
        tgt = torch.randint(0, 40, (batch_size, tgt_len))
        src_mask = torch.ones((batch_size, 1, 1, src_len), dtype=torch.bool)
        tgt_mask = causal_mask(tgt_len).expand(batch_size, -1, -1, -1)

        logits = self.model(src, tgt, src_mask, tgt_mask)

        self.assertEqual(logits.shape, (batch_size, tgt_len, 40))

    def test_causal_mask_blocks_future_tokens(self) -> None:
        src = torch.randint(0, 32, (1, 5))
        src_mask = torch.ones((1, 1, 1, 5), dtype=torch.bool)
        encoder_output = self.model.encode(src, src_mask)

        prefix = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long)
        changed_future = torch.tensor([[1, 2, 9, 8, 7]], dtype=torch.long)
        mask = causal_mask(prefix.size(1))

        prefix_output = self.model.decode(prefix, encoder_output, src_mask, mask)
        changed_output = self.model.decode(changed_future, encoder_output, src_mask, mask)

        torch.testing.assert_close(prefix_output[:, :2], changed_output[:, :2], atol=1e-6, rtol=1e-6)


class LstmBaselineTest(unittest.TestCase):
    def test_forward_shape(self) -> None:
        torch.manual_seed(0)
        model = Seq2SeqAttentionBaseline(
            src_vocab_size=32,
            tgt_vocab_size=40,
            embedding_dim=16,
            hidden_size=12,
            num_layers=2,
            dropout=0.0,
            src_pad_idx=0,
        )
        model.eval()

        src = torch.tensor([[1, 2, 3, 0], [4, 5, 0, 0]], dtype=torch.long)
        tgt = torch.tensor([[1, 6, 7], [1, 8, 0]], dtype=torch.long)
        src_mask = (src != 0).unsqueeze(1).unsqueeze(2)
        tgt_mask = causal_mask(tgt.size(1)).expand(src.size(0), -1, -1, -1)

        logits = model(src, tgt, src_mask, tgt_mask)

        self.assertEqual(logits.shape, (2, 3, 40))


if __name__ == "__main__":
    unittest.main()
