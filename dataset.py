import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

IGNORE_INDEX = -100
IM_START = "<|im_start|>"
IM_END = "<|im_end|>"


def format_chat(messages, add_generation_prompt: bool = False) -> str:
    """Renders a list of {'role','content'} dicts as ChatML text (SmolLM2 style)."""
    text = ""
    for m in messages:
        text += f"{IM_START}{m['role']}\n{m['content'].strip()}{IM_END}\n"
    if add_generation_prompt:
        text += f"{IM_START}assistant\n"
    return text


def encode_text(tokenizer, text: str):
    return tokenizer.encode(text, add_special_tokens=False).ids


class PackedCausalDataset(Dataset):
    """Pretrain dataset: reads memory-mapped uint16 token shards that were packed as
    one continuous stream. Shard length must be a multiple of (seq_len + 1) so each
    sample is input chunk[:-1] with labels chunk[1:] (next-token targets)."""

    def __init__(self, shard_paths, seq_len: int):
        self.seq_len = seq_len
        self.shards = [np.load(p, mmap_mode="r") for p in shard_paths]
        self.offsets = [0]
        for s in self.shards:
            assert len(s) % (seq_len + 1) == 0, f"bad shard length {len(s)}"
            self.offsets.append(self.offsets[-1] + len(s) // (seq_len + 1))
        self.num_samples = self.offsets[-1]

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        for j in range(len(self.shards)):
            if idx < self.offsets[j + 1]:
                local = idx - self.offsets[j]
                start = local * (self.seq_len + 1)
                chunk = self.shards[j][start : start + self.seq_len + 1]
                chunk = torch.from_numpy(chunk.astype(np.int64))
                return {"input_ids": chunk[:-1], "labels": chunk[1:]}
        raise IndexError(idx)


class ChatSFTDataset(Dataset):
    """SFT dataset from a jsonl of {'messages': [...]} conversations, formatted as
    ChatML. Loss is applied only where the *target* token (position i+1) belongs to
    an assistant turn; everything else is IGNORE_INDEX."""

    def __init__(self, path, tokenizer, max_len: int):
        self.max_len = max_len
        self.examples = []
        rows = _read_jsonl(path)
        for row in rows:
            messages = _fit_messages(row["messages"], tokenizer, max_len)
            ids, mask = _encode_conversation(tokenizer, messages)
            if len(ids) < 3 or len(ids) > max_len:
                continue
            input_ids = ids[:-1]
            labels = [
                ids[i + 1] if mask[i + 1] else IGNORE_INDEX
                for i in range(len(ids) - 1)
            ]
            if not any(l != IGNORE_INDEX for l in labels):
                continue
            self.examples.append((input_ids, labels))

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        input_ids, labels = self.examples[idx]
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


class DPODataset(Dataset):
    """DPO dataset from a jsonl of {'messages': [...], 'chosen': str, 'rejected': str}.
    Returns full sequences (prompt+completion) with labels covering only completion
    tokens, for chosen and rejected separately."""

    def __init__(self, path, tokenizer, max_len: int):
        self.examples = []
        rows = _read_jsonl(path)
        for row in rows:
            messages = _fit_messages(row["messages"], tokenizer, max_len)
            prompt_ids = encode_text(
                tokenizer, format_chat(messages, add_generation_prompt=True)
            )
            chosen_ids = encode_text(
                tokenizer, row["chosen"].strip() + IM_END + "\n"
            )
            rejected_ids = encode_text(
                tokenizer, row["rejected"].strip() + IM_END + "\n"
            )
            if len(chosen_ids) == 0 or len(rejected_ids) == 0:
                continue
            if len(prompt_ids) + max(len(chosen_ids), len(rejected_ids)) > max_len:
                continue
            self.examples.append((prompt_ids, chosen_ids, rejected_ids))

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        prompt_ids, chosen_ids, rejected_ids = self.examples[idx]
        return {
            "chosen": _prompt_completion_example(prompt_ids, chosen_ids),
            "rejected": _prompt_completion_example(prompt_ids, rejected_ids),
        }


def _prompt_completion_example(prompt_ids, completion_ids):
    full = prompt_ids + completion_ids
    input_ids = full[:-1]
    labels = [
        full[i + 1] if (i + 1) >= len(prompt_ids) else IGNORE_INDEX
        for i in range(len(full) - 1)
    ]
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }


def _fit_messages(messages, tokenizer, max_len):
    """Keeps the system message and drops the oldest turns until the conversation
    fits in max_len tokens."""
    messages = [dict(m) for m in messages if m.get("content")]
    def total_len(msgs):
        return len(_encode_conversation(tokenizer, msgs)[0])
    if total_len(messages) <= max_len:
        return messages
    system = [m for m in messages if m["role"] == "system"][:1]
    non_system = [m for m in messages if m["role"] != "system"]
    msgs = system + non_system
    while len(msgs) > 2 and total_len(msgs) > max_len:
        msgs = system + msgs[len(system) + 1 :]
    return msgs


def _encode_conversation(tokenizer, messages):
    """Tokenizes each message separately and concatenates, tracking which token
    positions belong to assistant turns."""
    ids, mask = [], []
    for m in messages:
        part_ids = encode_text(
            tokenizer, f"{IM_START}{m['role']}\n{m['content'].strip()}{IM_END}\n"
        )
        ids.extend(part_ids)
        mask.extend([m["role"] == "assistant"] * len(part_ids))
    return ids, mask


def _read_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def collate_pretrain(batch):
    return {
        "input_ids": torch.stack([b["input_ids"] for b in batch]),
        "labels": torch.stack([b["labels"] for b in batch]),
    }


def collate_chat(batch, pad_id: int):
    max_len = max(b["input_ids"].size(0) for b in batch)
    input_ids, labels = [], []
    for b in batch:
        n = b["input_ids"].size(0)
        pad = max_len - n
        input_ids.append(
            torch.cat([b["input_ids"], torch.full((pad,), pad_id, dtype=torch.long)])
        )
        labels.append(
            torch.cat([b["labels"], torch.full((pad,), IGNORE_INDEX, dtype=torch.long)])
        )
    return {"input_ids": torch.stack(input_ids), "labels": torch.stack(labels)}


def collate_dpo(batch, pad_id: int):
    all_seqs = [b[key]["input_ids"] for b in batch for key in ("chosen", "rejected")]
    max_len = max(s.size(0) for s in all_seqs)

    def pad_batch(key):
        seqs = [b[key]["input_ids"] for b in batch]
        lbls = [b[key]["labels"] for b in batch]
        padded_ids, padded_labels = [], []
        for s, l in zip(seqs, lbls):
            pad = max_len - s.size(0)
            padded_ids.append(
                torch.cat([s, torch.full((pad,), pad_id, dtype=torch.long)])
            )
            padded_labels.append(
                torch.cat([l, torch.full((pad,), IGNORE_INDEX, dtype=torch.long)])
            )
        return torch.stack(padded_ids), torch.stack(padded_labels)

    c_ids, c_labels = pad_batch("chosen")
    r_ids, r_labels = pad_batch("rejected")
    return {
        "chosen_input_ids": c_ids,
        "chosen_labels": c_labels,
        "rejected_input_ids": r_ids,
        "rejected_labels": r_labels,
    }


def sequence_logps(logits, labels, chunk: int = 256):
    """Per-sequence log-probability of the label tokens, computed in chunks with the
    fused cross-entropy kernel so a full [seq, vocab] float32 log_softmax is never
    materialized (keeps DPO within 8GB)."""
    losses = []
    for s in range(0, logits.size(1), chunk):
        lg = logits[:, s : s + chunk].float()
        lb = labels[:, s : s + chunk]
        nll = F.cross_entropy(
            lg.reshape(-1, lg.size(-1)),
            lb.reshape(-1),
            reduction="none",
            ignore_index=IGNORE_INDEX,
        )
        losses.append(nll.view(lb.shape))
    nll = torch.cat(losses, dim=1)
    mask = labels.ne(IGNORE_INDEX)
    return -(nll * mask).sum(-1), mask
