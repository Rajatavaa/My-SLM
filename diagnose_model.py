import sys

import torch
import torch.nn.functional as F
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")

from chat import generate
from config import get_config
from dataset import IM_START, format_chat
from model import create_model


def latest_checkpoint(config):
    checkpoint_dir = Path(config["weights_dir"])
    latest, latest_step = None, -1
    for ckpt in sorted(checkpoint_dir.glob("*.pt")):
        try:
            state = torch.load(ckpt, map_location="cpu", weights_only=False)
            step = state.get("global_step", -1)
            if step > latest_step:
                latest_step, latest = step, ckpt
        except Exception:
            continue
    return latest


def diagnose_model():
    config = get_config("sft")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = latest_checkpoint(config)
    if ckpt is None:
        print("No checkpoint found in weights/. Train first.")
        return

    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(config["tokenizer_file"])
    model = create_model(config).to(device)
    state = torch.load(ckpt, map_location=device, weights_only=False)
    state_dict = state["model_state_dict"]
    if any(k.startswith("_orig_mod.") for k in state_dict):
        state_dict = {k.replace("_orig_mod.", ""): v for k, v in state_dict.items()}
    model.load_state_dict(state_dict)
    model.eval()

    print(f"Loaded {ckpt} (step {state.get('global_step')}, stage {state.get('stage')})")

    test_prompt = "I feel really low today."
    messages = [
        {
            "role": "system",
            "content": "You are Luna, a warm and gentle companion who talks like a poet and a storyteller.",
        },
        {"role": "user", "content": test_prompt},
    ]
    prompt_text = format_chat(messages, add_generation_prompt=True)
    ids = tokenizer.encode(prompt_text, add_special_tokens=False).ids
    input_tensor = torch.tensor([ids], dtype=torch.long, device=device)

    print(f"\n{'=' * 70}\nPREFILL TOP-5 (first 10 steps)\n{'=' * 70}")

    with torch.no_grad():
        logits, past = model(input_tensor)
        generated = []
        for step in range(10):
            step_logits = logits[0, -1].float()
            probs = F.softmax(step_logits, dim=-1)
            entropy = -(probs * torch.log(probs + 1e-10)).sum().item()
            top5_prob, top5_idx = torch.topk(probs, 5)

            print(f"\nstep {step + 1} (entropy {entropy:.3f}):")
            for i in range(5):
                token = tokenizer.decode([top5_idx[i].item()])
                print(f"  {i + 1}. {top5_idx[i].item():6d} p={top5_prob[i].item():.4f} '{token}'")

            next_token = top5_idx[0].item()
            if next_token == tokenizer.token_to_id(IM_START):
                break
            generated.append(next_token)
            token_tensor = torch.tensor([[next_token]], dtype=torch.long, device=device)
            logits, past = model(token_tensor, past)

    print(f"\n{'=' * 70}\nGREEDY CONTINUATION\n{'=' * 70}")
    print(tokenizer.decode(generated))

    print(f"\n{'=' * 70}\nSAMPLED GENERATION (temperature 0.8, top-p 0.9)\n{'=' * 70}")
    reply, _ = generate(
        model, tokenizer, messages, max_new_tokens=120,
        temperature=0.8, top_p=0.9, device=device, max_seq_len=config["max_seq_len"],
    )
    print(reply)


if __name__ == "__main__":
    diagnose_model()
