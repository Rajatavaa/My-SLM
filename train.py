import argparse
import math
import sys
import time
from functools import partial
from pathlib import Path

import torch

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")
import torch.nn.functional as F
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from chat import generate
from config import get_config
from dataset import (
    DPODataset,
    PackedCausalDataset,
    ChatSFTDataset,
    IGNORE_INDEX,
    collate_chat,
    collate_dpo,
    collate_pretrain,
    sequence_logps,
)
from model import create_model


class WarmupCosineScheduler:
    def __init__(self, optimizer, warmup_steps, max_lr, total_steps, min_lr, current_step=0):
        self.optimizer = optimizer
        self.warmup_steps = warmup_steps
        self.max_lr = max_lr
        self.min_lr = min_lr
        self.total_steps = total_steps
        self.current_step = current_step

    def _update_lr(self):
        if self.current_step < self.warmup_steps:
            lr = self.max_lr * (self.current_step / max(1, self.warmup_steps))
        else:
            progress = (self.current_step - self.warmup_steps) / max(1, self.total_steps - self.warmup_steps)
            progress = min(1.0, max(0.0, progress))
            lr = self.min_lr + (self.max_lr - self.min_lr) * 0.5 * (1 + math.cos(math.pi * progress))
        for pg in self.optimizer.param_groups:
            pg["lr"] = lr

    def step(self):
        self.current_step += 1
        self._update_lr()

    def get_lr(self):
        return [pg["lr"] for pg in self.optimizer.param_groups]

    def state_dict(self):
        return {"current_step": self.current_step}

    def load_state_dict(self, state_dict):
        self.current_step = state_dict["current_step"]
        self._update_lr()


def load_tokenizer(config):
    from tokenizers import Tokenizer

    path = Path(config["tokenizer_file"])
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python prepare_data.py` first to download the tokenizer and build data/."
        )
    return Tokenizer.from_file(str(path))


def build_model(config, device, compile_model=True):
    model = create_model(config).to(device)
    if compile_model and hasattr(torch, "compile"):
        model = torch.compile(model)
    return model


def load_init_checkpoint(model, path, device):
    if not path:
        return
    if not Path(path).exists():
        print(f"WARNING: init_from checkpoint '{path}' not found; starting fresh")
        return
    print(f"Initializing from {path}")
    state = torch.load(path, map_location=device, weights_only=False)
    state_dict = state["model_state_dict"] if "model_state_dict" in state else state
    if any(k.startswith("_orig_mod.") for k in state_dict):
        state_dict = {k.replace("_orig_mod.", ""): v for k, v in state_dict.items()}
    model.load_state_dict(state_dict, strict=True)


def load_optimizer(config, model):
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        (no_decay if param.ndim < 2 else decay).append(param)
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": config["weight_decay"]},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=config["lr"],
        betas=tuple(config["betas"]),
        eps=1e-8,
    )


def save_checkpoint(path, model, optimizer, scheduler, scaler, global_step, epoch, best_val_loss, config):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "global_step": global_step,
            "epoch": epoch,
            "best_val_loss": best_val_loss,
            "stage": config["stage"],
            "config": {k: v for k, v in config.items()},
        },
        path,
    )


def get_latest_checkpoint(config):
    checkpoint_dir = Path(config["weights_dir"])
    latest, latest_step = None, -1
    if not checkpoint_dir.exists():
        return None
    for ckpt in checkpoint_dir.glob(f"{config['stage']}_*.pt"):
        try:
            state = torch.load(ckpt, map_location="cpu", weights_only=False)
            step = state.get("global_step", -1)
            if step > latest_step:
                latest_step, latest = step, ckpt
        except Exception:
            continue
    return str(latest) if latest else None


def build_dataloaders(config, tokenizer):
    data_dir = Path(config["data_dir"])
    pad_id = tokenizer.token_to_id("<|im_end|>") or 0

    if config["stage"] == "pretrain":
        train_shards = sorted(data_dir.glob("pretrain_train_shard_*.npy"))
        val_shards = sorted(data_dir.glob("pretrain_val_shard_*.npy"))
        if not train_shards:
            raise FileNotFoundError(
                "No pretrain shards in data/. Run `python prepare_data.py --stage pretrain` first."
            )
        train_ds = PackedCausalDataset([str(p) for p in train_shards], config["seq_len"])
        val_ds = PackedCausalDataset([str(p) for p in val_shards], config["seq_len"]) if val_shards else None
        collate = collate_pretrain
        workers = config.get("num_workers_pretrain", 2)
    elif config["stage"] == "sft":
        train_ds = ChatSFTDataset(data_dir / "sft_train.jsonl", tokenizer, config["seq_len"])
        val_ds = ChatSFTDataset(data_dir / "sft_val.jsonl", tokenizer, config["seq_len"])
        collate = partial(collate_chat, pad_id=pad_id)
        workers = 0
    elif config["stage"] == "dpo":
        train_ds = DPODataset(data_dir / "dpo_train.jsonl", tokenizer, config["seq_len"])
        val_ds = DPODataset(data_dir / "dpo_val.jsonl", tokenizer, config["seq_len"])
        collate = partial(collate_dpo, pad_id=pad_id)
        workers = 0
    else:
        raise ValueError(config["stage"])

    train_loader = DataLoader(
        train_ds,
        batch_size=config["batch_size"],
        shuffle=True,
        drop_last=True,
        collate_fn=collate,
        num_workers=workers,
        pin_memory=True,
    )
    val_loader = (
        DataLoader(val_ds, batch_size=config["batch_size"], shuffle=False, collate_fn=collate, num_workers=0)
        if val_ds is not None and len(val_ds) > 0
        else None
    )
    print(f"dataset: train {len(train_ds)} samples, val {len(val_ds) if val_ds else 0} samples")
    return train_loader, val_loader


def lm_loss(logits, labels, vocab_size):
    return F.cross_entropy(
        logits.view(-1, vocab_size), labels.view(-1), ignore_index=IGNORE_INDEX
    )


@torch.no_grad()
def validate_lm(model, val_loader, vocab_size, device):
    model.eval()
    total, count = 0.0, 0
    for batch in val_loader:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)
        with autocast("cuda"):
            logits, _ = model(input_ids)
        loss = lm_loss(logits, labels, vocab_size)
        total += loss.item()
        count += 1
    model.train()
    return total / max(1, count)


def dpo_ref_and_policy_logps(model, ref_model, batch):
    device = next(model.parameters()).device
    c_ids = batch["chosen_input_ids"].to(device)
    c_labels = batch["chosen_labels"].to(device)
    r_ids = batch["rejected_input_ids"].to(device)
    r_labels = batch["rejected_labels"].to(device)
    ids = torch.cat([c_ids, r_ids], dim=0)
    labels = torch.cat([c_labels, r_labels], dim=0)

    with autocast("cuda"):
        pol_logits, _ = model(ids)
    pol_logp, pol_mask = sequence_logps(pol_logits.float(), labels)
    n = c_ids.size(0)
    pol_c, pol_r = pol_logp[:n], pol_logp[n:]

    with torch.no_grad(), autocast("cuda"):
        ref_logits, _ = ref_model(ids)
    ref_logp, ref_mask = sequence_logps(ref_logits.float(), labels)
    ref_c, ref_r = ref_logp[:n], ref_logp[n:]

    return pol_c, pol_r, ref_c, ref_r


def train(config):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")
    torch.manual_seed(config["seed"])

    weights_dir = Path(config["weights_dir"])
    weights_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(Path(config["runs_dir"]) / config["stage"])

    tokenizer = load_tokenizer(config)
    vocab_size = config["vocab_size"]

    model = build_model(config, device, compile_model=config.get("compile", True))
    print(f"model params: {model.num_params():,}")

    ref_model = None
    if config["stage"] == "dpo":
        ref_model = create_model(config).to(device)
        load_init_checkpoint(ref_model, config["init_from"], device)
        ref_model.eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)

    if config["stage"] != "pretrain" and config["init_from"]:
        load_init_checkpoint(model, config["init_from"], device)

    optimizer = load_optimizer(config, model)
    scaler = GradScaler("cuda")

    train_loader, val_loader = build_dataloaders(config, tokenizer)

    steps_per_epoch = max(1, len(train_loader) // config["grad_accum"])
    total_steps = steps_per_epoch * config["epochs"]
    scheduler = WarmupCosineScheduler(
        optimizer,
        warmup_steps=config["warmup_steps"],
        max_lr=config["lr"],
        total_steps=total_steps,
        min_lr=config["lr"] * config["min_lr_ratio"],
    )
    print(f"optimizer steps planned: {total_steps} ({config['epochs']} epochs)")

    global_step, initial_epoch, batches_to_skip = 0, 0, 0
    best_val_loss = float("inf")

    resume_path = get_latest_checkpoint(config)
    if resume_path:
        print(f"Resuming from {resume_path}")
        state = torch.load(resume_path, map_location=device, weights_only=False)
        state_dict = state["model_state_dict"]
        ckpt_has_prefix = any(k.startswith("_orig_mod.") for k in state_dict)
        model_expects_prefix = next(iter(model.state_dict())).startswith("_orig_mod.")
        if ckpt_has_prefix and not model_expects_prefix:
            state_dict = {k.replace("_orig_mod.", ""): v for k, v in state_dict.items()}
        elif not ckpt_has_prefix and model_expects_prefix:
            state_dict = {"_orig_mod." + k: v for k, v in state_dict.items()}
        model.load_state_dict(state_dict)
        optimizer.load_state_dict(state["optimizer_state_dict"])
        scheduler.load_state_dict(state["scheduler_state_dict"])
        if "scaler_state_dict" in state:
            scaler.load_state_dict(state["scaler_state_dict"])
        global_step = state["global_step"]
        best_val_loss = state.get("best_val_loss", float("inf"))
        completed_micro = global_step * config["grad_accum"]
        batches_to_skip = completed_micro % len(train_loader)
        if batches_to_skip == 0 and global_step > 0:
            initial_epoch = state["epoch"] + 1
        else:
            initial_epoch = state["epoch"]
        if batches_to_skip:
            print(f"Skipping first {batches_to_skip} batches of epoch {initial_epoch}")

    accumulation_counter = 0
    t0 = time.time()
    tokens_seen = 0

    for epoch in range(initial_epoch, config["epochs"]):
        model.train()
        batch_iterator = tqdm(train_loader, desc=f"[{config['stage']}] epoch {epoch:02d}")
        epoch_loss, num_batches = 0.0, 0

        for batch_index, batch in enumerate(batch_iterator):
            if epoch == initial_epoch and batches_to_skip and batch_index < batches_to_skip:
                continue

            if config["stage"] == "dpo":
                beta = config.get("beta", 0.1)
                pol_c, pol_r, ref_c, ref_r = dpo_ref_and_policy_logps(model, ref_model, batch)
                chosen_rewards = beta * (pol_c - ref_c)
                rejected_rewards = beta * (pol_r - ref_r)
                loss = (
                    -F.logsigmoid(chosen_rewards - rejected_rewards).mean()
                )
                acc = (chosen_rewards > rejected_rewards).float().mean().item()
                margin = (chosen_rewards - rejected_rewards).mean().item()
                tokens_seen += batch["chosen_input_ids"].numel() + batch["rejected_input_ids"].numel()
            else:
                input_ids = batch["input_ids"].to(device, non_blocking=True)
                labels = batch["labels"].to(device, non_blocking=True)
                with autocast("cuda"):
                    logits, _ = model(input_ids)
                    loss = lm_loss(logits, labels, vocab_size)
                acc = margin = None
                tokens_seen += input_ids.numel()

            if not torch.isfinite(loss):
                optimizer.zero_grad(set_to_none=True)
                continue

            scaled_loss = loss / config["grad_accum"]
            scaler.scale(scaled_loss).backward()

            epoch_loss += loss.item()
            num_batches += 1
            accumulation_counter += 1

            postfix = {"loss": f"{loss.item():.3f}", "lr": f"{scheduler.get_lr()[0]:.2e}"}
            if acc is not None:
                postfix["acc"] = f"{acc:.2f}"
            batch_iterator.set_postfix(postfix)

            global_micro = global_step * config["grad_accum"] + accumulation_counter
            writer.add_scalar("train loss", loss.item(), global_micro)
            writer.add_scalar("learning rate", scheduler.get_lr()[0], global_micro)
            if acc is not None:
                writer.add_scalar("dpo accuracy", acc, global_micro)
                writer.add_scalar("dpo margin", margin, global_micro)

            if accumulation_counter % config["grad_accum"] == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), config["grad_clip"])
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                accumulation_counter = 0

                if global_step % config["checkpoint_interval"] == 0:
                    save_checkpoint(
                        weights_dir / f"{config['stage']}_step_{global_step}.pt",
                        model, optimizer, scheduler, scaler, global_step, epoch,
                        best_val_loss, config,
                    )

                if val_loader is not None and global_step % config["val_interval"] == 0:
                    if config["stage"] == "dpo":
                        val_loss = validate_dpo(model, ref_model, val_loader, config)
                    else:
                        val_loss = validate_lm(model, val_loader, vocab_size, device)
                    writer.add_scalar("val loss", val_loss, global_step)
                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        save_checkpoint(
                            weights_dir / f"{config['stage']}_best.pt",
                            model, optimizer, scheduler, scaler, global_step, epoch,
                            best_val_loss, config,
                        )
                        print(f"\nnew best val loss {best_val_loss:.4f} at step {global_step}")

                writer.flush()

        if accumulation_counter % config["grad_accum"] != 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), config["grad_clip"])
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1
            accumulation_counter = 0

        avg_epoch_loss = epoch_loss / max(1, num_batches)
        elapsed = time.time() - t0
        tok_per_s = tokens_seen / max(1e-6, elapsed)
        print(
            f"\nepoch {epoch:02d} avg loss: {avg_epoch_loss:.4f} | "
            f"{global_step} optimizer steps | ~{tok_per_s:,.0f} tok/s"
        )
        writer.add_scalar("epoch avg loss", avg_epoch_loss, epoch)

        improved = False
        if val_loader is not None:
            if config["stage"] == "dpo":
                val_loss = validate_dpo(model, ref_model, val_loader, config)
            else:
                val_loss = validate_lm(model, val_loader, vocab_size, device)
            writer.add_scalar("val loss", val_loss, global_step)
            print(f"val loss: {val_loss:.4f}")
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                improved = True
        else:
            improved = True

        save_checkpoint(
            weights_dir / f"{config['stage']}_epoch_{epoch:02d}.pt",
            model, optimizer, scheduler, scaler, global_step, epoch, best_val_loss, config,
        )
        if improved:
            save_checkpoint(
                weights_dir / f"{config['stage']}_best.pt",
                model, optimizer, scheduler, scaler, global_step, epoch, best_val_loss, config,
            )

        if config["stage"] == "sft":
            model.eval()
            sample_msgs = [
                {"role": "system", "content": "You are Luna, a warm and gentle companion who talks like a poet and a storyteller."},
                {"role": "user", "content": "I feel really low today."},
            ]
            reply, _ = generate(
                model, tokenizer, sample_msgs, max_new_tokens=80,
                temperature=0.8, top_p=0.9, device=device, max_seq_len=config["max_seq_len"],
            )
            print(f"sample reply: {reply}")
            model.train()

    writer.close()
    print("training complete")


@torch.no_grad()
def validate_dpo(model, ref_model, val_loader, config):
    device = next(model.parameters()).device
    model.eval()
    total, count = 0.0, 0
    for batch in val_loader:
        beta = config.get("beta", 0.1)
        pol_c, pol_r, ref_c, ref_r = dpo_ref_and_policy_logps(model, ref_model, batch)
        rewards_c = beta * (pol_c - ref_c)
        rewards_r = beta * (pol_r - ref_r)
        loss = -F.logsigmoid(rewards_c - rewards_r).mean()
        total += loss.item()
        count += 1
    model.train()
    return total / max(1, count)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", default="pretrain", choices=["pretrain", "sft", "dpo"])
    args = parser.parse_args()
    config = get_config(args.stage)
    train(config)

