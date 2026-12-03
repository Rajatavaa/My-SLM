import argparse
import sys
from pathlib import Path

import torch
from torch.amp import autocast

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")

from config import get_config
from dataset import IM_END, format_chat
from model import create_model

PERSONA_SYSTEM = (
    "You are Luna, a warm and gentle companion. You talk like a poet and a "
    "storyteller: soft, vivid, encouraging. You keep replies short and human. "
    "When the user feels low, you comfort them first, and if it helps, you offer "
    "a small verse or a tiny story. You never lecture; you walk beside the user."
)


def load_model_and_tokenizer(checkpoint, stage="sft"):
    config = get_config(stage)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(config["tokenizer_file"])

    model = create_model(config).to(device)
    state = torch.load(checkpoint, map_location=device, weights_only=False)
    state_dict = state["model_state_dict"] if "model_state_dict" in state else state
    if any(k.startswith("_orig_mod.") for k in state_dict):
        state_dict = {k.replace("_orig_mod.", ""): v for k, v in state_dict.items()}
    model.load_state_dict(state_dict)
    model.eval()
    print(f"loaded {checkpoint} ({model.num_params():,} params) on {device}")
    return model, tokenizer, config, device


def _top_p_sample(logits, temperature, top_p, generated_ids, repetition_penalty):
    logits = logits.float()

    if repetition_penalty != 1.0 and generated_ids:
        for token_id in set(generated_ids):
            if logits[token_id] > 0:
                logits[token_id] /= repetition_penalty
            else:
                logits[token_id] *= repetition_penalty

    logits = logits / max(1e-6, temperature)
    probs = torch.softmax(logits, dim=-1)

    sorted_probs, sorted_idx = torch.sort(probs, descending=True)
    cumulative = torch.cumsum(sorted_probs, dim=-1)
    remove = cumulative - sorted_probs > top_p
    remove[0] = False
    sorted_probs[remove] = 0.0
    sorted_probs = sorted_probs / sorted_probs.sum()

    next_sorted = torch.multinomial(sorted_probs, 1)
    return sorted_idx[next_sorted].item()


@torch.no_grad()
def generate(
    model,
    tokenizer,
    messages,
    max_new_tokens=256,
    temperature=0.8,
    top_p=0.9,
    repetition_penalty=1.15,
    device=None,
    max_seq_len=2048,
):
    """Full inference loop with KV cache. Returns (reply_text, updated_messages)."""
    im_end_id = tokenizer.token_to_id(IM_END)
    if im_end_id is None:
        raise ValueError(f"tokenizer has no {IM_END} token; run prepare_data.py first")

    use_amp = device is not None and device.type == "cuda"
    context = messages
    while True:
        prompt_text = format_chat(context, add_generation_prompt=True)
        prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False).ids
        if len(prompt_ids) + max_new_tokens <= max_seq_len or len(context) <= 2:
            break
        for i, m in enumerate(context):
            if m["role"] != "system":
                context = [context[0]] + context[i + 1 :]
                break

    ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    with autocast("cuda", enabled=use_amp):
        logits, past = model(ids)
    generated_ids = []

    for _ in range(max_new_tokens):
        next_token = _top_p_sample(
            logits[0, -1], temperature, top_p, generated_ids, repetition_penalty
        )
        if next_token == im_end_id:
            break
        generated_ids.append(next_token)
        token_tensor = torch.tensor([[next_token]], dtype=torch.long, device=device)
        with autocast("cuda", enabled=use_amp):
            logits, past = model(token_tensor, past)

    reply = tokenizer.decode(generated_ids)
    context = context + [{"role": "assistant", "content": reply}]
    return reply, context


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="weights/sft_best.pt")
    parser.add_argument("--stage", default="sft")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    args = parser.parse_args()

    model, tokenizer, config, device = load_model_and_tokenizer(args.checkpoint, args.stage)
    messages = [{"role": "system", "content": PERSONA_SYSTEM}]

    print("Chat with Luna (Ctrl+C or 'quit' to exit)\n")
    while True:
        try:
            user_input = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nbye — take care of yourself.")
            break
        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit"):
            print("bye — take care of yourself.")
            break

        messages.append({"role": "user", "content": user_input})
        reply, messages = generate(
            model,
            tokenizer,
            messages,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            device=device,
            max_seq_len=config["max_seq_len"],
        )
        print(f"luna> {reply}\n")


if __name__ == "__main__":
    main()
