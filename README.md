# Transformer Translation Project

English-to-Spanish translation models on `opus_books`, built from the architecture in Vaswani et al. (2017). The first version followed Umar Jamil's walkthrough; from there I rebuilt and extended it, with a held-out test set, corpus BLEU evaluation, an LSTM-with-attention baseline, beam search, BPE tokenization, dynamic batching, label smoothing, Noam warmup, gradient clipping, and a depth-ablation harness.

## What changed from the tutorial version

Four correctness bugs were sitting in the original implementation. All four are gone:

- LayerNorm now has per-feature affine parameters instead of scalars. The original `nn.Parameter(torch.ones(1))` was learning two numbers total across a 512-dim layer.
- Greedy decoding concatenates on the sequence dimension. The original used `torch.cat`'s default `dim=0`, growing the batch dimension instead of the sequence.
- `build_transformer(..., dropout=...)` actually reaches every dropout layer now.
- The projection layer returns raw logits; training uses `CrossEntropyLoss` instead of NLLLoss-on-log_softmax.

Beyond fixing bugs, the additions are:

- Reproducible 80/10/10 train/val/test split, seed `42`
- Corpus BLEU via `sacrebleu`
- TensorBoard for train loss, val loss, val BLEU, test loss, test BLEU
- Best-checkpoint saving by val BLEU
- Label smoothing `0.1`, Noam warmup with `4000` steps, gradient clipping at `1.0`, optional mixed precision on CUDA
- BPE tokenizer (16K vocab) instead of WordLevel
- Dynamic per-batch padding with length bucketing
- Beam-search decoding
- `translate.py` for single-sentence demos
- Unit tests for forward-pass shape and causal masking
- Depth ablation over `N = 2, 4, 6`
- LSTM seq2seq-with-attention baseline trained on the same split

## Dataset and tokenization

Hugging Face `opus_books`, `en-es`. 80% train, 10% val, 10% test. BPE tokenizer, 16K vocab. Max sequence length `128`.

The original config had `seq_len = 350`, which left most of every batch as padding. After inspecting the length distribution under the BPE tokenizer, the source-side 99th percentile sits at about `134` tokens and the target-side at about `126`. So `128` covers nearly everything while cutting the batch's compute waste substantially.

## Models

### Transformer

`d_model = 512`, `N = 6`, `h = 8`, `d_ff = 2048`, dropout `0.1`. Label smoothing `0.1`. Noam warmup, 4000 steps.

### Baseline

Encoder-decoder LSTM with additive attention. 2-layer bidirectional encoder, 2-layer decoder, hidden size `256`, embedding size `256`. Same train/val/test split as the Transformer so the comparison is honest.

## Status

The infrastructure is complete; the training is not. I don't have GPU access right now, so the runs that produced the checked-in artifacts are smoke tests: 32 training examples, 4 validation, 4 test. They confirm the pipeline runs end-to-end. They are not BLEU numbers worth quoting.

Read this repo as a demonstration of the build, not as a benchmark report.

Once I have GPU time, the code is set up to fill in the metrics. The training loop already writes:

- `artifacts/transformer_metrics.json`, `artifacts/lstm_metrics.json`, `artifacts/ablation_results.json`
- `artifacts/transformer_curves.png`, `artifacts/lstm_curves.png`
- Best checkpoints by val BLEU in `weights/`

## Results (smoke runs only; will be replaced after real training)

| Model | Params | Val BLEU | Test BLEU |
| --- | ---: | ---: | ---: |
| Transformer (N=6) | 68.7M | 0.0 | 0.0 |
| LSTM + attention | 16.9M | 0.0 | 0.0 |

Eventually:

| Model | Params | Val BLEU | Test BLEU |
| --- | ---: | ---: | ---: |
| Transformer (N=6) | 68.7M | _pending_ | _pending_ |
| LSTM + attention | 16.9M | _pending_ | _pending_ |
| Transformer (N=2) | _pending_ | _pending_ | _pending_ |
| Transformer (N=4) | _pending_ | _pending_ | _pending_ |

## How to run

```bash
pip install torch datasets tokenizers tensorboard sacrebleu matplotlib tqdm
```

Train:

```bash
python train.py --model-type transformer
python train.py --model-type lstm
```

Depth ablation:

```bash
python experiments.py
```

Translate one sentence with the best checkpoint:

```bash
python translate.py "How are you today?" --model-type transformer --beam-size 4
```

TensorBoard:

```bash
tensorboard --logdir runs
```

## Project structure

- `model.py`: Transformer implementation
- `baseline_model.py`: LSTM seq2seq with additive attention
- `dataset.py`: tokenized dataset, dynamic padding, causal masks, bucketing
- `train.py`: training, validation, BLEU eval, checkpointing, ablations
- `translate.py`: single-sentence inference
- `tests/test_model.py`: shape and causal-mask unit tests

## Attribution

- Vaswani et al., *Attention Is All You Need* (2017)
- Umar Jamil's Transformer walkthrough; the starting point for the first version of this repo
