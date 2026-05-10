# Transformer Translation Project

This project trains English-to-Spanish translation models on `opus_books` and started from the architecture in Vaswani et al. (2017), using Umar Jamil's walkthrough as the original implementation reference point. The code is now extended well beyond the tutorial baseline with quantitative evaluation, a held-out test set, a seq2seq LSTM attention baseline, beam-search inference, dynamic padding and bucketing, BPE tokenization, mixed-precision support, label smoothing, Noam warmup, gradient clipping, and ablation tooling.

## What Changed Beyond The Tutorial

- Fixed the core correctness bugs:
  - LayerNorm now uses per-feature affine parameters.
  - Greedy decoding now concatenates on the sequence dimension.
  - `build_transformer(..., dropout=...)` now threads dropout through the full model stack.
  - The projection layer now returns raw logits and training uses `CrossEntropyLoss`.
- Added portfolio-grade evaluation:
  - reproducible `80/10/10` train/validation/test split with seed `42`
  - corpus BLEU with `sacrebleu`
  - TensorBoard logging for train loss, validation loss, validation BLEU, test loss, and test BLEU
  - best-checkpoint saving by validation BLEU
- Added training details from the paper and common practice:
  - label smoothing `0.1`
  - Noam learning-rate warmup with `4000` warmup steps
  - gradient clipping at `1.0`
  - optional mixed precision on CUDA
- Added further engineering polish:
  - BPE tokenization instead of WordLevel
  - dynamic per-batch padding and length bucketing
  - beam search decoding
  - `translate.py` for single-sentence demos
  - unit tests for output shape and causal masking
  - ablation workflow over Transformer depth (`N = 2, 4, 6`)
  - LSTM seq2seq-with-attention baseline on the same split

## Dataset And Tokenization

- Dataset: Hugging Face `opus_books`, `en-es`
- Split: `80%` train, `10%` validation, `10%` test
- Tokenizer: BPE
- Default maximum sequence length: `128`

The sequence length was reduced from `350` after inspecting the data distribution. With the current tokenizer, the source-side 99th percentile is about `134` tokens and the target-side 99th percentile is about `126`, so `128` is a much more efficient default than `350` while still covering almost all examples.

## Models

### Transformer

- `d_model = 512`
- `N = 6`
- `h = 8`
- `d_ff = 2048`
- dropout `= 0.1`
- label smoothing `= 0.1`
- Noam warmup with `4000` steps

### Baseline

- encoder-decoder LSTM with additive attention
- 2-layer bidirectional encoder
- 2-layer decoder
- hidden size `= 256`
- embedding size `= 256`

## Status

Infrastructure is complete, but full training runs require GPU access that I do not currently have. The checked-in artifact files are smoke-test runs on `32` training examples and `4/4` validation/test examples, which confirms the pipeline runs end to end without claiming meaningful BLEU.

This repo is best understood as a demonstration of the architecture, training loop, evaluation harness, inference path, baseline comparison framework, and ablation tooling rather than a benchmark report with headline translation numbers.

## Results

Current smoke-test artifacts:

- Transformer: `0.0` test BLEU, `68.7M` parameters
- LSTM baseline: `0.0` test BLEU, `16.9M` parameters

If GPU access becomes available later, the code is already set up to produce full metrics from:

- `artifacts/transformer_metrics.json`
- `artifacts/lstm_metrics.json`
- `artifacts/ablation_results.json`

The training code is already set up to write:

- loss/BLEU curves as PNG:
  - `artifacts/transformer_curves.png`
  - `artifacts/lstm_curves.png`
- epoch/test metrics as JSON
- best checkpoints by validation BLEU in `weights/`

## How To Run

Install dependencies in your Python environment:

```bash
pip install torch datasets tokenizers tensorboard sacrebleu matplotlib tqdm
```

Train the Transformer:

```bash
python train.py --model-type transformer
```

Train the LSTM baseline:

```bash
python train.py --model-type lstm
```

Run the depth ablation:

```bash
python experiments.py
```

Translate a single sentence with the best checkpoint:

```bash
python translate.py "How are you today?" --model-type transformer --beam-size 4
```

Launch TensorBoard:

```bash
tensorboard --logdir runs
```

## Suggested Full Experiment Table

Once full runs complete, replace the smoke numbers above with a table like this:

| Model | Params | Val BLEU | Test BLEU |
| --- | ---: | ---: | ---: |
| Transformer (N=6) | _fill from metrics_ | _fill_ | _fill_ |
| LSTM + attention | _fill from metrics_ | _fill_ | _fill_ |
| Transformer (N=2) | _fill from ablation_ | _fill_ | _fill_ |
| Transformer (N=4) | _fill from ablation_ | _fill_ | _fill_ |

## Project Structure

- `model.py`: Transformer implementation
- `baseline_model.py`: LSTM seq2seq attention baseline
- `dataset.py`: tokenized dataset, dynamic padding, causal masks, bucketing
- `train.py`: training, validation, BLEU evaluation, checkpointing, ablations
- `translate.py`: single-sentence inference
- `tests/test_model.py`: shape and causal-mask unit tests

## Attribution

- Vaswani et al., *Attention Is All You Need* (2017)
- Umar Jamil's Transformer walkthrough as the original tutorial starting point for the first version of this repo
