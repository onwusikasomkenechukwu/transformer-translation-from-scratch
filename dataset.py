from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any, Sequence

import torch
from torch import Tensor
from torch.utils.data import Dataset, Sampler


def causal_mask(size: int) -> Tensor:
    return torch.tril(torch.ones((1, 1, size, size), dtype=torch.bool))


@dataclass(frozen=True)
class TokenizedTranslationSample:
    src_ids: list[int]
    tgt_ids: list[int]
    src_text: str
    tgt_text: str


class BilingualDataset(Dataset[dict[str, Any]]):
    def __init__(
        self,
        ds: Sequence[Any],
        tokenizer_src: Any,
        tokenizer_tgt: Any,
        src_lang: str,
        tgt_lang: str,
        seq_len: int,
    ) -> None:
        super().__init__()
        self.tokenizer_src = tokenizer_src
        self.tokenizer_tgt = tokenizer_tgt
        self.lang_src = src_lang
        self.lang_tgt = tgt_lang
        self.seq_len = seq_len

        self.src_sos_id = tokenizer_src.token_to_id("[SOS]")
        self.src_eos_id = tokenizer_src.token_to_id("[EOS]")
        self.src_pad_id = tokenizer_src.token_to_id("[PAD]")
        self.tgt_sos_id = tokenizer_tgt.token_to_id("[SOS]")
        self.tgt_eos_id = tokenizer_tgt.token_to_id("[EOS]")
        self.tgt_pad_id = tokenizer_tgt.token_to_id("[PAD]")

        self.samples: list[TokenizedTranslationSample] = []
        self.dropped_examples = 0

        for item in ds:
            translation = item["translation"]
            src_text = translation[self.lang_src]
            tgt_text = translation[self.lang_tgt]
            src_ids = tokenizer_src.encode(src_text).ids
            tgt_ids = tokenizer_tgt.encode(tgt_text).ids

            if len(src_ids) + 2 > seq_len or len(tgt_ids) + 1 > seq_len:
                self.dropped_examples += 1
                continue

            self.samples.append(
                TokenizedTranslationSample(
                    src_ids=src_ids,
                    tgt_ids=tgt_ids,
                    src_text=src_text,
                    tgt_text=tgt_text,
                )
            )

        if not self.samples:
            raise ValueError(
                f"No usable samples found for seq_len={seq_len}. Increase seq_len or inspect tokenization."
            )

        self.lengths = [max(len(sample.src_ids) + 2, len(sample.tgt_ids) + 1) for sample in self.samples]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = self.samples[index]
        return {
            "src_ids": sample.src_ids,
            "tgt_ids": sample.tgt_ids,
            "src_text": sample.src_text,
            "tgt_text": sample.tgt_text,
        }

    def collate_fn(self, batch: list[dict[str, Any]]) -> dict[str, Tensor | list[str]]:
        batch_size = len(batch)
        src_seq_len = max(len(item["src_ids"]) + 2 for item in batch)
        tgt_seq_len = max(len(item["tgt_ids"]) + 1 for item in batch)

        encoder_input = torch.full((batch_size, src_seq_len), self.src_pad_id, dtype=torch.long)
        decoder_input = torch.full((batch_size, tgt_seq_len), self.tgt_pad_id, dtype=torch.long)
        label = torch.full((batch_size, tgt_seq_len), self.tgt_pad_id, dtype=torch.long)

        src_texts: list[str] = []
        tgt_texts: list[str] = []

        for index, item in enumerate(batch):
            src_ids = item["src_ids"]
            tgt_ids = item["tgt_ids"]

            encoder_tokens = [self.src_sos_id, *src_ids, self.src_eos_id]
            decoder_tokens = [self.tgt_sos_id, *tgt_ids]
            label_tokens = [*tgt_ids, self.tgt_eos_id]

            encoder_input[index, : len(encoder_tokens)] = torch.tensor(encoder_tokens, dtype=torch.long)
            decoder_input[index, : len(decoder_tokens)] = torch.tensor(decoder_tokens, dtype=torch.long)
            label[index, : len(label_tokens)] = torch.tensor(label_tokens, dtype=torch.long)

            src_texts.append(item["src_text"])
            tgt_texts.append(item["tgt_text"])

        encoder_mask = (encoder_input != self.src_pad_id).unsqueeze(1).unsqueeze(2)
        decoder_padding_mask = (decoder_input != self.tgt_pad_id).unsqueeze(1).unsqueeze(2)
        decoder_mask = decoder_padding_mask & causal_mask(decoder_input.size(1))

        return {
            "encoder_input": encoder_input,
            "decoder_input": decoder_input,
            "encoder_mask": encoder_mask,
            "decoder_mask": decoder_mask,
            "label": label,
            "src_text": src_texts,
            "tgt_text": tgt_texts,
        }


class LengthBucketBatchSampler(Sampler[list[int]]):
    def __init__(
        self,
        lengths: Sequence[int],
        batch_size: int,
        shuffle: bool = True,
        drop_last: bool = False,
        bucket_size_multiplier: int = 50,
        seed: int = 42,
    ) -> None:
        self.lengths = list(lengths)
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.bucket_size_multiplier = max(bucket_size_multiplier, 1)
        self.seed = seed
        self.epoch = 0

    def __iter__(self):
        indices = list(range(len(self.lengths)))
        rng = random.Random(self.seed + self.epoch)

        if self.shuffle:
            rng.shuffle(indices)

        pool_size = self.batch_size * self.bucket_size_multiplier
        pooled_batches: list[list[int]] = []

        for start in range(0, len(indices), pool_size):
            pool = indices[start : start + pool_size]
            pool.sort(key=lambda idx: self.lengths[idx])

            for batch_start in range(0, len(pool), self.batch_size):
                batch = pool[batch_start : batch_start + self.batch_size]
                if len(batch) == self.batch_size or not self.drop_last:
                    pooled_batches.append(batch)

        if self.shuffle:
            rng.shuffle(pooled_batches)

        yield from pooled_batches

    def __len__(self) -> int:
        if self.drop_last:
            return len(self.lengths) // self.batch_size
        return math.ceil(len(self.lengths) / self.batch_size)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch
