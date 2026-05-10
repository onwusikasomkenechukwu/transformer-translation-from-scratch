from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any


def get_config(model_type: str = "transformer") -> dict[str, Any]:
    base_config: dict[str, Any] = {
        "batch_size": 32,
        "num_epochs": 20,
        "seq_len": 128,
        "lang_src": "en",
        "lang_tgt": "es",
        "split_seed": 42,
        "train_split": 0.8,
        "val_split": 0.1,
        "test_split": 0.1,
        "tokenizer_type": "bpe",
        "tokenizer_vocab_size": 16000,
        "tokenizer_file": "tokenizer_{tokenizer_type}_{lang}.json",
        "model_folder": "weights",
        "artifact_folder": "artifacts",
        "preload": None,
        "label_smoothing": 0.1,
        "warmup_steps": 4000,
        "max_grad_norm": 1.0,
        "beam_size": 4,
        "use_amp": True,
        "num_workers": 0,
        "bucket_size_multiplier": 50,
        "validation_examples": 2,
        "max_train_examples": None,
        "max_eval_examples": None,
        "weight_decay": 0.0,
    }

    if model_type == "transformer":
        base_config.update(
            {
                "model_type": "transformer",
                "d_model": 512,
                "num_layers": 6,
                "num_heads": 8,
                "dropout": 0.1,
                "d_ff": 2048,
                "lr": 1.0,
                "adam_betas": (0.9, 0.98),
                "adam_eps": 1e-9,
                "model_basename": "transformer_",
                "experiment_name": "runs/transformer",
            }
        )
    elif model_type == "lstm":
        base_config.update(
            {
                "model_type": "lstm",
                "embedding_dim": 256,
                "hidden_size": 256,
                "num_layers": 2,
                "dropout": 0.2,
                "lr": 3e-4,
                "adam_betas": (0.9, 0.999),
                "adam_eps": 1e-8,
                "model_basename": "lstm_",
                "experiment_name": "runs/lstm",
            }
        )
    else:
        raise ValueError(f"Unsupported model_type: {model_type}")

    return base_config


def with_overrides(config: dict[str, Any], **overrides: Any) -> dict[str, Any]:
    updated = deepcopy(config)
    updated.update(overrides)
    return updated


def get_weights_file_path(config: dict[str, Any], epoch: str) -> str:
    model_folder = Path(config["model_folder"])
    return str(model_folder / f'{config["model_basename"]}{epoch}.pt')


def get_best_weights_file_path(config: dict[str, Any]) -> str:
    model_folder = Path(config["model_folder"])
    return str(model_folder / f'{config["model_basename"]}best.pt')


def get_last_weights_file_path(config: dict[str, Any]) -> str:
    model_folder = Path(config["model_folder"])
    return str(model_folder / f'{config["model_basename"]}last.pt')


def get_metrics_file_path(config: dict[str, Any]) -> str:
    artifact_folder = Path(config["artifact_folder"])
    return str(artifact_folder / f'{config["model_basename"]}metrics.json')


def get_curve_file_path(config: dict[str, Any]) -> str:
    artifact_folder = Path(config["artifact_folder"])
    return str(artifact_folder / f'{config["model_basename"]}curves.png')


def get_ablation_results_path() -> str:
    return str(Path("artifacts") / "ablation_results.json")


def get_ablation_plot_path() -> str:
    return str(Path("artifacts") / "ablation_tradeoff.png")


def get_tokenizer_file_path(config: dict[str, Any], lang: str) -> Path:
    return Path(
        config["tokenizer_file"].format(
            tokenizer_type=config["tokenizer_type"],
            lang=lang,
        )
    )
