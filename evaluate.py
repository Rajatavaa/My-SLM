import argparse
import math
import sys
from functools import partial
from pathlib import Path

import torch

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")
from torch.amp import autocast
from torch.utils.data import DataLoader
import torch.nn.functional as F

from chat import load_model_and_tokenizer, generate
from config import get_config
from dataset import (
    PackedCausalDataset,
    ChatSFTDataset,
    IGNORE_INDEX,
    collate_chat,
    collate_pretrain,
)

SAMPLE_PROMPTS = [
    "I feel really low today. Nothing went right.",
    "Write me a short poem about the rain.",
    "I failed my exam and I feel terrible.",
    "Tell me a tiny story about hope.",
    "I can't sleep, my mind won't stop.",
]


@torch.no_grad()
def eval_loss_on_shards(model, config, device):
    shards = sorted(Path(config["data_dir"]).glob("pretrain_val_shard_*.npy"))
    if not shards:
        return None
    ds = PackedCausalDataset([str(p) for p in shards], config["seq_len"])
    loader = DataLoader(ds, batch_size=config["batch_size"], collate_fn=collate_pretrain)
    total, count = 0.0, 0
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)
        with autocast("cuda", enabled=device.type == "cuda"):
            logits, _ = model(input_ids)
        loss = F.cross_entropy(
            logits.view(-1, logits.size(-1)), labels.view(-1), ignore_index=IGNORE_INDEX
        )
        total += loss.item()
        count += 1
    return total / max(1, count)


@torch.no_grad()
def eval_loss_on_chat(model, tokenizer, config, device, max_batches=100):
    ds = ChatSFTDataset(Path(config["data_dir"]) / "sft_val.jsonl", tokenizer, config["seq_len"])
    if len(ds) == 0:
        return None
    pad_id = tokenizer.token_to_id("<|im_end|>") or 0
    loader = DataLoader(
        ds,
        batch_size=config["batch_size"],
        collate_fn=partial(collate_chat, pad_id=pad_id),
    )
    total, count = 0.0, 0
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)
        with autocast("cuda", enabled=device.type == "cuda"):
            logits, _ = model(input_ids)
        loss = F.cross_entropy(
            logits.view(-1, logits.size(-1)), labels.view(-1), ignore_index=IGNORE_INDEX
        )
        total += loss.item()
        count += 1
        if count >= max_batches:
            break
    return total / max(1, count)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="weights/sft_best.pt")
    parser.add_argument("--stage", default="sft")
    args = parser.parse_args()

    model, tokenizer, config, device = load_model_and_tokenizer(args.checkpoint, args.stage)

    if args.stage == "pretrain":
        loss = eval_loss_on_shards(model, config, device)
    else:
        loss = eval_loss_on_chat(model, tokenizer, config, device)

    if loss is not None:
        print(f"\nvalidation loss: {loss:.4f} | perplexity: {math.exp(loss):.2f}")
    else:
        print("\nno validation data found (run prepare_data.py)")

    print("\n" + "=" * 60)
    print("SAMPLE GENERATIONS")
    print("=" * 60)
    for prompt in SAMPLE_PROMPTS:
        messages = [
            {
                "role": "system",
                "content": (
                    "You are Luna, a warm and gentle companion who talks like a "
                    "poet and a storyteller."
                ),
            },
            {"role": "user", "content": prompt},
        ]
        reply, _ = generate(
            model,
            tokenizer,
            messages,
            max_new_tokens=120,
            device=device,
            max_seq_len=config["max_seq_len"],
        )
        print(f"\nuser > {prompt}")
        print(f"luna > {reply}")
        print("-" * 60)


if __name__ == "__main__":
    main()
