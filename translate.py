from __future__ import annotations

import argparse

import torch
from tokenizers import Tokenizer

from config import get_best_weights_file_path, get_config, get_tokenizer_file_path
from train import beam_search_decode, get_model


def encode_source_sentence(tokenizer: Tokenizer, text: str, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    src_ids = tokenizer.encode(text).ids
    tokens = [
        tokenizer.token_to_id("[SOS]"),
        *src_ids,
        tokenizer.token_to_id("[EOS]"),
    ]
    source = torch.tensor(tokens, dtype=torch.long, device=device).unsqueeze(0)
    source_mask = (source != tokenizer.token_to_id("[PAD]")).unsqueeze(1).unsqueeze(2)
    return source, source_mask


def main() -> None:
    parser = argparse.ArgumentParser(description="Translate a single sentence with a trained checkpoint.")
    parser.add_argument("text", type=str, help="Source sentence to translate.")
    parser.add_argument("--model-type", choices=["transformer", "lstm"], default="transformer")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--beam-size", type=int, default=4)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = get_config(args.model_type)
    checkpoint_path = args.checkpoint or get_best_weights_file_path(config)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    checkpoint_config = checkpoint.get("config", config)

    tokenizer_src = Tokenizer.from_file(str(get_tokenizer_file_path(checkpoint_config, checkpoint_config["lang_src"])))
    tokenizer_tgt = Tokenizer.from_file(str(get_tokenizer_file_path(checkpoint_config, checkpoint_config["lang_tgt"])))

    model = get_model(
        checkpoint_config,
        tokenizer_src.get_vocab_size(),
        tokenizer_tgt.get_vocab_size(),
        tokenizer_src.token_to_id("[PAD]"),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    source, source_mask = encode_source_sentence(tokenizer_src, args.text, device)
    output_ids = beam_search_decode(
        model=model,
        source=source,
        source_mask=source_mask,
        tokenizer_tgt=tokenizer_tgt,
        max_len=checkpoint_config["seq_len"],
        device=device,
        beam_size=args.beam_size,
    )

    special_ids = {
        tokenizer_tgt.token_to_id("[SOS]"),
        tokenizer_tgt.token_to_id("[EOS]"),
        tokenizer_tgt.token_to_id("[PAD]"),
    }
    decoded = tokenizer_tgt.decode([token_id for token_id in output_ids.tolist() if token_id not in special_ids])
    print(decoded.strip())


if __name__ == "__main__":
    main()
