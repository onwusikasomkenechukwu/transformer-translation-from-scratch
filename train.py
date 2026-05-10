from __future__ import annotations

import argparse
import json
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import sacrebleu
import torch
import torch.nn as nn
from datasets import load_dataset
from tokenizers import Tokenizer, decoders
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.trainers import BpeTrainer
from torch import Tensor
from torch.cuda.amp import GradScaler
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Subset, random_split
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from baseline_model import Seq2SeqAttentionBaseline
from config import (
    get_ablation_plot_path,
    get_ablation_results_path,
    get_best_weights_file_path,
    get_config,
    get_curve_file_path,
    get_last_weights_file_path,
    get_metrics_file_path,
    get_tokenizer_file_path,
    get_weights_file_path,
    with_overrides,
)
from dataset import BilingualDataset, LengthBucketBatchSampler, causal_mask
from model import Transformer, build_transformer


SPECIAL_TOKENS = ["[UNK]", "[PAD]", "[SOS]", "[EOS]"]


@dataclass
class DataBundle:
    train_loader: DataLoader
    val_loader: DataLoader
    test_loader: DataLoader
    train_dataset: BilingualDataset
    val_dataset: BilingualDataset
    test_dataset: BilingualDataset
    tokenizer_src: Tokenizer
    tokenizer_tgt: Tokenizer
    stats: dict[str, Any]


def get_all_sentences(ds: Any, lang: str):
    for item in ds:
        yield item["translation"][lang]


def get_or_build_tokenizer(config: dict[str, Any], ds: Any, lang: str) -> Tokenizer:
    tokenizer_path = get_tokenizer_file_path(config, lang)
    if not tokenizer_path.exists():
        tokenizer = Tokenizer(BPE(unk_token="[UNK]"))
        tokenizer.pre_tokenizer = Whitespace()
        tokenizer.decoder = decoders.BPEDecoder()
        trainer = BpeTrainer(
            vocab_size=config["tokenizer_vocab_size"],
            min_frequency=2,
            special_tokens=SPECIAL_TOKENS,
        )
        tokenizer.train_from_iterator(get_all_sentences(ds, lang), trainer=trainer)
        tokenizer.save(str(tokenizer_path))
    else:
        tokenizer = Tokenizer.from_file(str(tokenizer_path))
    return tokenizer


def maybe_limit_subset(ds: Any, limit: int | None) -> Any:
    if limit is None or limit >= len(ds):
        return ds
    return Subset(ds, list(range(limit)))


def build_length_stats(ds_raw: Any, tokenizer_src: Tokenizer, tokenizer_tgt: Tokenizer, config: dict[str, Any]) -> dict[str, Any]:
    src_lengths: list[int] = []
    tgt_lengths: list[int] = []

    for item in ds_raw:
        src_lengths.append(len(tokenizer_src.encode(item["translation"][config["lang_src"]]).ids) + 2)
        tgt_lengths.append(len(tokenizer_tgt.encode(item["translation"][config["lang_tgt"]]).ids) + 1)

    src_tensor = torch.tensor(src_lengths, dtype=torch.float32)
    tgt_tensor = torch.tensor(tgt_lengths, dtype=torch.float32)

    return {
        "src_max": int(src_tensor.max().item()),
        "src_p95": int(torch.quantile(src_tensor, 0.95).item()),
        "src_p99": int(torch.quantile(src_tensor, 0.99).item()),
        "tgt_max": int(tgt_tensor.max().item()),
        "tgt_p95": int(torch.quantile(tgt_tensor, 0.95).item()),
        "tgt_p99": int(torch.quantile(tgt_tensor, 0.99).item()),
        "src_mean": round(src_tensor.mean().item(), 2),
        "tgt_mean": round(tgt_tensor.mean().item(), 2),
    }


def get_ds(config: dict[str, Any]) -> DataBundle:
    ds_raw = load_dataset("opus_books", f'{config["lang_src"]}-{config["lang_tgt"]}', split="train")

    tokenizer_src = get_or_build_tokenizer(config, ds_raw, config["lang_src"])
    tokenizer_tgt = get_or_build_tokenizer(config, ds_raw, config["lang_tgt"])

    total_size = len(ds_raw)
    train_size = int(total_size * config["train_split"])
    val_size = int(total_size * config["val_split"])
    test_size = total_size - train_size - val_size

    generator = torch.Generator().manual_seed(config["split_seed"])
    train_ds_raw, val_ds_raw, test_ds_raw = random_split(
        ds_raw, [train_size, val_size, test_size], generator=generator
    )

    train_ds_raw = maybe_limit_subset(train_ds_raw, config["max_train_examples"])
    val_ds_raw = maybe_limit_subset(val_ds_raw, config["max_eval_examples"])
    test_ds_raw = maybe_limit_subset(test_ds_raw, config["max_eval_examples"])

    train_dataset = BilingualDataset(
        train_ds_raw,
        tokenizer_src,
        tokenizer_tgt,
        config["lang_src"],
        config["lang_tgt"],
        config["seq_len"],
    )
    val_dataset = BilingualDataset(
        val_ds_raw,
        tokenizer_src,
        tokenizer_tgt,
        config["lang_src"],
        config["lang_tgt"],
        config["seq_len"],
    )
    test_dataset = BilingualDataset(
        test_ds_raw,
        tokenizer_src,
        tokenizer_tgt,
        config["lang_src"],
        config["lang_tgt"],
        config["seq_len"],
    )

    train_sampler = LengthBucketBatchSampler(
        train_dataset.lengths,
        batch_size=config["batch_size"],
        shuffle=True,
        drop_last=False,
        bucket_size_multiplier=config["bucket_size_multiplier"],
        seed=config["split_seed"],
    )
    val_sampler = LengthBucketBatchSampler(
        val_dataset.lengths,
        batch_size=1,
        shuffle=False,
        drop_last=False,
        bucket_size_multiplier=1,
        seed=config["split_seed"],
    )
    test_sampler = LengthBucketBatchSampler(
        test_dataset.lengths,
        batch_size=1,
        shuffle=False,
        drop_last=False,
        bucket_size_multiplier=1,
        seed=config["split_seed"],
    )

    train_loader = DataLoader(
        train_dataset,
        batch_sampler=train_sampler,
        collate_fn=train_dataset.collate_fn,
        num_workers=config["num_workers"],
    )
    val_loader = DataLoader(
        val_dataset,
        batch_sampler=val_sampler,
        collate_fn=val_dataset.collate_fn,
        num_workers=config["num_workers"],
    )
    test_loader = DataLoader(
        test_dataset,
        batch_sampler=test_sampler,
        collate_fn=test_dataset.collate_fn,
        num_workers=config["num_workers"],
    )

    stats = build_length_stats(ds_raw, tokenizer_src, tokenizer_tgt, config)
    stats.update(
        {
            "train_examples": len(train_dataset),
            "val_examples": len(val_dataset),
            "test_examples": len(test_dataset),
            "train_dropped": train_dataset.dropped_examples,
            "val_dropped": val_dataset.dropped_examples,
            "test_dropped": test_dataset.dropped_examples,
        }
    )

    return DataBundle(
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        test_dataset=test_dataset,
        tokenizer_src=tokenizer_src,
        tokenizer_tgt=tokenizer_tgt,
        stats=stats,
    )


def get_model(
    config: dict[str, Any],
    vocab_src_len: int,
    vocab_tgt_len: int,
    src_pad_idx: int,
) -> nn.Module:
    if config["model_type"] == "transformer":
        return build_transformer(
            src_vocab_size=vocab_src_len,
            tgt_vocab_size=vocab_tgt_len,
            src_seq_len=config["seq_len"],
            tgt_seq_len=config["seq_len"],
            d_model=config["d_model"],
            N=config["num_layers"],
            h=config["num_heads"],
            dropout=config["dropout"],
            d_ff=config["d_ff"],
        )

    if config["model_type"] == "lstm":
        return Seq2SeqAttentionBaseline(
            src_vocab_size=vocab_src_len,
            tgt_vocab_size=vocab_tgt_len,
            embedding_dim=config["embedding_dim"],
            hidden_size=config["hidden_size"],
            num_layers=config["num_layers"],
            dropout=config["dropout"],
            src_pad_idx=src_pad_idx,
        )

    raise ValueError(f'Unsupported model_type: {config["model_type"]}')


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def create_optimizer(model: nn.Module, config: dict[str, Any]) -> torch.optim.Optimizer:
    return torch.optim.Adam(
        model.parameters(),
        lr=config["lr"],
        betas=config["adam_betas"],
        eps=config["adam_eps"],
        weight_decay=config["weight_decay"],
    )


def create_scheduler(optimizer: torch.optim.Optimizer, config: dict[str, Any]) -> LambdaLR | None:
    if config["model_type"] != "transformer":
        return None

    warmup_steps = config["warmup_steps"]
    d_model = config["d_model"]

    def lr_lambda(step: int) -> float:
        step = max(step, 1)
        return (d_model ** -0.5) * min(step ** -0.5, step * (warmup_steps ** -1.5))

    return LambdaLR(optimizer, lr_lambda=lr_lambda)


def decode_token_ids(tokenizer: Tokenizer, token_ids: list[int]) -> str:
    filtered_ids = [
        token_id
        for token_id in token_ids
        if token_id
        not in {
            tokenizer.token_to_id("[SOS]"),
            tokenizer.token_to_id("[EOS]"),
            tokenizer.token_to_id("[PAD]"),
        }
    ]
    return tokenizer.decode(filtered_ids).strip()


def greedy_decode(
    model: nn.Module,
    source: Tensor,
    source_mask: Tensor,
    tokenizer_tgt: Tokenizer,
    max_len: int,
    device: torch.device,
) -> Tensor:
    sos_idx = tokenizer_tgt.token_to_id("[SOS]")
    eos_idx = tokenizer_tgt.token_to_id("[EOS]")

    encoder_output = model.encode(source, source_mask)
    decoder_input = torch.full((1, 1), sos_idx, dtype=source.dtype, device=device)

    while decoder_input.size(1) < max_len:
        decoder_mask = causal_mask(decoder_input.size(1)).to(device=device)
        out = model.decode(decoder_input, encoder_output, source_mask, decoder_mask)
        logits = model.project(out[:, -1])
        next_token = torch.argmax(logits, dim=-1)
        next_token_tensor = next_token.unsqueeze(1).to(dtype=source.dtype)
        decoder_input = torch.cat([decoder_input, next_token_tensor], dim=1)

        if next_token.item() == eos_idx:
            break

    return decoder_input.squeeze(0)


def beam_search_decode(
    model: nn.Module,
    source: Tensor,
    source_mask: Tensor,
    tokenizer_tgt: Tokenizer,
    max_len: int,
    device: torch.device,
    beam_size: int,
) -> Tensor:
    if beam_size <= 1:
        return greedy_decode(model, source, source_mask, tokenizer_tgt, max_len, device)

    sos_idx = tokenizer_tgt.token_to_id("[SOS]")
    eos_idx = tokenizer_tgt.token_to_id("[EOS]")
    encoder_output = model.encode(source, source_mask)

    beams: list[tuple[Tensor, float]] = [
        (torch.full((1, 1), sos_idx, dtype=source.dtype, device=device), 0.0)
    ]
    completed: list[tuple[Tensor, float]] = []

    while beams:
        next_beams: list[tuple[Tensor, float]] = []
        all_finished = True

        for tokens, score in beams:
            if tokens.size(1) >= max_len or tokens[0, -1].item() == eos_idx:
                completed.append((tokens, score))
                continue

            all_finished = False
            decoder_mask = causal_mask(tokens.size(1)).to(device=device)
            out = model.decode(tokens, encoder_output, source_mask, decoder_mask)
            logits = model.project(out[:, -1])
            log_probs = torch.log_softmax(logits, dim=-1)
            top_log_probs, top_indices = torch.topk(log_probs, beam_size, dim=-1)

            for branch in range(beam_size):
                next_token = top_indices[0, branch].view(1, 1).to(dtype=source.dtype)
                next_score = score + float(top_log_probs[0, branch].item())
                next_tokens = torch.cat([tokens, next_token], dim=1)
                next_beams.append((next_tokens, next_score))

        if all_finished:
            break

        beams = sorted(
            next_beams,
            key=lambda item: item[1] / max(item[0].size(1), 1),
            reverse=True,
        )[:beam_size]

    candidates = completed or beams
    best_tokens, _ = max(candidates, key=lambda item: item[1] / max(item[0].size(1), 1))
    return best_tokens.squeeze(0)


def evaluate_loss(model: nn.Module, dataloader: DataLoader, loss_fn: nn.Module, device: torch.device) -> float:
    total_loss = 0.0
    total_batches = 0

    with torch.no_grad():
        for batch in dataloader:
            encoder_input = batch["encoder_input"].to(device)
            decoder_input = batch["decoder_input"].to(device)
            encoder_mask = batch["encoder_mask"].to(device)
            decoder_mask = batch["decoder_mask"].to(device)
            label = batch["label"].to(device)

            logits = model(encoder_input, decoder_input, encoder_mask, decoder_mask)
            loss = loss_fn(logits.reshape(-1, logits.size(-1)), label.reshape(-1))
            total_loss += float(loss.item())
            total_batches += 1

    return total_loss / max(total_batches, 1)


def run_validation(
    model: nn.Module,
    validation_ds: DataLoader,
    tokenizer_tgt: Tokenizer,
    max_len: int,
    device: torch.device,
    print_msg: Any,
    global_step: int,
    writer: SummaryWriter,
    loss_fn: nn.Module,
    num_examples: int = 2,
    beam_size: int = 4,
) -> dict[str, Any]:
    model.eval()

    expected: list[str] = []
    predicted: list[str] = []
    displayed_examples = 0

    with torch.no_grad():
        for batch in validation_ds:
            encoder_input = batch["encoder_input"].to(device)
            encoder_mask = batch["encoder_mask"].to(device)

            assert encoder_input.size(0) == 1, "Batch size should be 1 for validation and decoding"

            model_output = beam_search_decode(
                model=model,
                source=encoder_input,
                source_mask=encoder_mask,
                tokenizer_tgt=tokenizer_tgt,
                max_len=max_len,
                device=device,
                beam_size=beam_size,
            )
            model_output_text = decode_token_ids(tokenizer_tgt, model_output.detach().cpu().tolist())
            target_text = batch["tgt_text"][0]

            expected.append(target_text)
            predicted.append(model_output_text)

            if displayed_examples < num_examples:
                print_msg("-" * 80)
                print_msg(f'Source: {batch["src_text"][0]}')
                print_msg(f"Expected: {target_text}")
                print_msg(f"Predicted: {model_output_text}")
                displayed_examples += 1

    bleu = sacrebleu.corpus_bleu(predicted, [expected]).score
    val_loss = evaluate_loss(model, validation_ds, loss_fn, device)
    writer.add_scalar("val/loss", val_loss, global_step)
    writer.add_scalar("val/bleu", bleu, global_step)
    writer.flush()

    return {
        "loss": val_loss,
        "bleu": bleu,
        "predictions": predicted,
        "references": expected,
    }


def save_checkpoint(
    path: str,
    epoch: int,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: LambdaLR | None,
    scaler: GradScaler,
    global_step: int,
    best_val_bleu: float,
    config: dict[str, Any],
) -> None:
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "scaler_state_dict": scaler.state_dict(),
            "global_step": global_step,
            "best_val_bleu": best_val_bleu,
            "config": config,
        },
        path,
    )


def load_checkpoint(
    path: str,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: LambdaLR | None,
    scaler: GradScaler,
    device: torch.device,
) -> tuple[int, int, float]:
    state = torch.load(path, map_location=device)
    model.load_state_dict(state["model_state_dict"])
    optimizer.load_state_dict(state["optimizer_state_dict"])
    if scheduler is not None and state.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(state["scheduler_state_dict"])
    if state.get("scaler_state_dict") is not None:
        scaler.load_state_dict(state["scaler_state_dict"])
    return state["epoch"] + 1, state["global_step"], state.get("best_val_bleu", float("-inf"))


def plot_training_curves(history: list[dict[str, float]], config: dict[str, Any]) -> None:
    if not history:
        return

    epochs = [entry["epoch"] + 1 for entry in history]
    train_losses = [entry["train_loss"] for entry in history]
    val_losses = [entry["val_loss"] for entry in history]
    val_bleus = [entry["val_bleu"] for entry in history]

    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(epochs, train_losses, label="Train Loss")
    plt.plot(epochs, val_losses, label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.title("Loss Curves")

    plt.subplot(1, 2, 2)
    plt.plot(epochs, val_bleus, label="Val BLEU", color="tab:green")
    plt.xlabel("Epoch")
    plt.ylabel("BLEU")
    plt.legend()
    plt.title("Validation BLEU")

    plt.tight_layout()
    plt.savefig(get_curve_file_path(config), dpi=200)
    plt.close()


def save_metrics(metrics: dict[str, Any], config: dict[str, Any]) -> None:
    with Path(get_metrics_file_path(config)).open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)


def train_model(config: dict[str, Any]) -> dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(config["use_amp"] and device.type == "cuda")
    print(f"Using device: {device}")

    Path(config["model_folder"]).mkdir(parents=True, exist_ok=True)
    Path(config["artifact_folder"]).mkdir(parents=True, exist_ok=True)

    data = get_ds(config)
    print(f"Dataset stats: {json.dumps(data.stats, indent=2)}")

    src_pad_idx = data.tokenizer_src.token_to_id("[PAD]")
    tgt_pad_idx = data.tokenizer_tgt.token_to_id("[PAD]")

    model = get_model(
        config,
        data.tokenizer_src.get_vocab_size(),
        data.tokenizer_tgt.get_vocab_size(),
        src_pad_idx,
    ).to(device)

    writer = SummaryWriter(config["experiment_name"])
    optimizer = create_optimizer(model, config)
    scheduler = create_scheduler(optimizer, config)
    scaler = GradScaler(enabled=use_amp)
    loss_fn = nn.CrossEntropyLoss(
        ignore_index=tgt_pad_idx,
        label_smoothing=config["label_smoothing"],
    ).to(device)

    initial_epoch = 0
    global_step = 0
    best_val_bleu = float("-inf")

    if config["preload"]:
        model_filename = (
            get_best_weights_file_path(config)
            if config["preload"] == "best"
            else get_weights_file_path(config, config["preload"])
        )
        print(f"Loading model weights from {model_filename}")
        initial_epoch, global_step, best_val_bleu = load_checkpoint(
            model_filename, model, optimizer, scheduler, scaler, device
        )

    history: list[dict[str, float]] = []

    for epoch in range(initial_epoch, config["num_epochs"]):
        if hasattr(data.train_loader.batch_sampler, "set_epoch"):
            data.train_loader.batch_sampler.set_epoch(epoch)

        model.train()
        batch_iterator = tqdm(data.train_loader, desc=f'{config["model_type"]} epoch {epoch:02d}')
        running_loss = 0.0
        num_batches = 0

        for batch in batch_iterator:
            encoder_input = batch["encoder_input"].to(device)
            decoder_input = batch["decoder_input"].to(device)
            encoder_mask = batch["encoder_mask"].to(device)
            decoder_mask = batch["decoder_mask"].to(device)
            label = batch["label"].to(device)

            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(encoder_input, decoder_input, encoder_mask, decoder_mask)
                loss = loss_fn(logits.reshape(-1, logits.size(-1)), label.reshape(-1))

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=config["max_grad_norm"])
            scaler.step(optimizer)
            scaler.update()

            if scheduler is not None:
                scheduler.step()
                current_lr = scheduler.get_last_lr()[0]
            else:
                current_lr = optimizer.param_groups[0]["lr"]

            running_loss += float(loss.item())
            num_batches += 1
            batch_iterator.set_postfix(loss=f"{loss.item():6.3f}", lr=f"{current_lr:.2e}")
            writer.add_scalar("train/loss", float(loss.item()), global_step)
            writer.add_scalar("train/lr", current_lr, global_step)
            global_step += 1

        train_loss = running_loss / max(num_batches, 1)
        validation_metrics = run_validation(
            model=model,
            validation_ds=data.val_loader,
            tokenizer_tgt=data.tokenizer_tgt,
            max_len=config["seq_len"],
            device=device,
            print_msg=print,
            global_step=global_step,
            writer=writer,
            loss_fn=loss_fn,
            num_examples=config["validation_examples"],
            beam_size=config["beam_size"],
        )

        val_bleu = float(validation_metrics["bleu"])
        val_loss = float(validation_metrics["loss"])
        if val_bleu > best_val_bleu:
            best_val_bleu = val_bleu
            save_checkpoint(
                get_best_weights_file_path(config),
                epoch,
                model,
                optimizer,
                scheduler,
                scaler,
                global_step,
                best_val_bleu,
                config,
            )

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_bleu": val_bleu,
            }
        )

        last_checkpoint = get_last_weights_file_path(config)
        save_checkpoint(
            last_checkpoint,
            epoch,
            model,
            optimizer,
            scheduler,
            scaler,
            global_step,
            best_val_bleu,
            config,
        )
        save_checkpoint(
            get_weights_file_path(config, f"{epoch:02d}"),
            epoch,
            model,
            optimizer,
            scheduler,
            scaler,
            global_step,
            best_val_bleu,
            config,
        )

    best_model_path = get_best_weights_file_path(config)
    if Path(best_model_path).exists():
        checkpoint = torch.load(best_model_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])

    test_metrics = run_validation(
        model=model,
        validation_ds=data.test_loader,
        tokenizer_tgt=data.tokenizer_tgt,
        max_len=config["seq_len"],
        device=device,
        print_msg=print,
        global_step=global_step,
        writer=writer,
        loss_fn=loss_fn,
        num_examples=config["validation_examples"],
        beam_size=config["beam_size"],
    )
    writer.add_scalar("test/loss", test_metrics["loss"], global_step)
    writer.add_scalar("test/bleu", test_metrics["bleu"], global_step)
    writer.close()

    metrics = {
        "model_type": config["model_type"],
        "parameter_count": count_parameters(model),
        "best_val_bleu": best_val_bleu,
        "test_bleu": float(test_metrics["bleu"]),
        "test_loss": float(test_metrics["loss"]),
        "history": history,
        "dataset": data.stats,
        "config": config,
    }
    save_metrics(metrics, config)
    plot_training_curves(history, config)
    return metrics


def run_ablation_suite(base_config: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    base = base_config or get_config("transformer")
    variants = [
        with_overrides(base, experiment_name="runs/transformer_n2", model_basename="transformer_n2_", num_layers=2),
        with_overrides(base, experiment_name="runs/transformer_n4", model_basename="transformer_n4_", num_layers=4),
        with_overrides(base, experiment_name="runs/transformer_n6", model_basename="transformer_n6_", num_layers=6),
    ]

    results: list[dict[str, Any]] = []
    for variant in variants:
        metrics = train_model(variant)
        results.append(
            {
                "name": variant["model_basename"].removesuffix("_"),
                "num_layers": variant["num_layers"],
                "parameter_count": metrics["parameter_count"],
                "best_val_bleu": metrics["best_val_bleu"],
                "test_bleu": metrics["test_bleu"],
            }
        )

    with Path(get_ablation_results_path()).open("w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)

    plt.figure(figsize=(6, 4))
    parameter_counts = [item["parameter_count"] / 1_000_000 for item in results]
    bleus = [item["test_bleu"] for item in results]
    labels = [f'N={item["num_layers"]}' for item in results]
    plt.scatter(parameter_counts, bleus, color="tab:blue")
    for x_value, y_value, label in zip(parameter_counts, bleus, labels):
        plt.annotate(label, (x_value, y_value), textcoords="offset points", xytext=(5, 5))
    plt.xlabel("Parameters (Millions)")
    plt.ylabel("Test BLEU")
    plt.title("Transformer Depth Trade-off")
    plt.tight_layout()
    plt.savefig(get_ablation_plot_path(), dpi=200)
    plt.close()

    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train translation models on OPUS Books en-es.")
    parser.add_argument("--model-type", choices=["transformer", "lstm"], default="transformer")
    parser.add_argument("--num-epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--preload", type=str, default=None)
    parser.add_argument("--beam-size", type=int, default=None)
    parser.add_argument("--max-train-examples", type=int, default=None)
    parser.add_argument("--max-eval-examples", type=int, default=None)
    parser.add_argument("--run-ablation", action="store_true")
    return parser.parse_args()


def apply_cli_overrides(config: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    overrides = {
        "num_epochs": args.num_epochs,
        "batch_size": args.batch_size,
        "seq_len": args.seq_len,
        "preload": args.preload,
        "beam_size": args.beam_size,
        "max_train_examples": args.max_train_examples,
        "max_eval_examples": args.max_eval_examples,
    }
    cleaned = {key: value for key, value in overrides.items() if value is not None}
    return with_overrides(config, **cleaned)


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    arguments = parse_args()
    base_config = get_config(arguments.model_type)
    config = apply_cli_overrides(base_config, arguments)
    if arguments.run_ablation:
        run_ablation_suite(config)
    else:
        train_model(config)
