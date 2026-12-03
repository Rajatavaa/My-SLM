# My-SLM — Technical Notes

**Project:** "Luna" — a ~135M-param English chat companion that converses warmly and weaves
poems, tiny stories, and motivation into replies when the user feels low.
**Date:** 2026-12-03 · **Status:** code complete + smoke-tested; training not yet run.

This document records the full redesign from the old encoder-decoder translation codebase to a
SmolLM2-style decoder-only pipeline, everything that was verified, findings made along the way,
and the remaining to-do list.

---

## 1. Goal and design decisions

| Decision | Choice | Reason |
|---|---|---|
| Persona | Chat companion ("Luna"), poems/stories woven into replies | user goal: emotional support companion |
| Architecture | SmolLM2-135M class, decoder-only | standard for chat; unlocks HF ecosystem |
| Stack | Custom training loop (kept) | learning project; user preference |
| Language | English only | best tiny-model quality; data availability |
| Training machine | RTX 2060 Super 8 GB (Turing) | fp16 + GradScaler (Turing has **no bf16**); batch sizes tuned for 8 GB |
| Datasets | HF download only (no local data) | user had none locally |

### Why the old architecture was replaced
The original repo (TinyStories/BanglaNMT experiments) was an encoder-decoder seq2seq
Transformer (2017 recipe: sinusoidal PE, post-norm LayerNorm, ReLU FFN, untied embeddings,
plain Adam, explicit masks). That shape cannot do chat (nothing to encode; chat is
next-token prediction over a flattened conversation) and `train.py` was already broken
mid-migration (`model.encode`/`model.decode` did not exist on `Transformer`, old
`transformer_work()` signature, BanglaNMT loader still wired in).

---

## 2. Architecture (model.py)

SmolLM2-135M-class decoder-only causal LM:

| Hyperparameter | Value |
|---|---|
| vocab_size | 49,152 (SmolLM2 tokenizer) |
| d_model | 576 |
| n_layers | 30 |
| n_heads / n_kv_heads | 9 / 3 (**GQA**) |
| d_ff (SwiGLU) | 1536 |
| max_seq_len (RoPE table) | 2048, rope_base 10000 |
| dropout | 0.0 |
| Embeddings | **tied** input/output, no biases anywhere |
| Params | **134,515,008** total (106,203,456 non-embedding) — measured |

Component map (old → new):
- Sinusoidal positional encoding → **RoPE** (`RotaryEmbedding`, rotate q/k by angle ∝ position)
- Post-norm LayerNorm → **pre-norm RMSNorm** (fp32 internal, no bias, eps 1e-6)
- ReLU FFN → **SwiGLU** `down(silu(gate(x)) * up(x))`
- Explicit attention masks → **fused SDPA**: `is_causal=True` for training/prefill;
  explicit positional mask only when decoding >1 token with a KV cache; unmasked when decoding 1 token
- Separate lm_head → **weight tying** (`lm_head.weight = tok_emb.weight`)
- Init: normal std=0.02, plus GPT-2-style residual scaling (o_proj/down_proj × 1/√(2·n_layers))

`forward(idx, past_key_values=None) → (logits, new_kvs)` — supports incremental generation.
`create_model(config)` is the factory; `model.num_params()` for counting.

---

## 3. Repository layout after the rewrite

| File | Role |
|---|---|
| `model.py` | SmolLM architecture (RMSNorm, RoPE, GQA attention, SwiGLU, KV cache) |
| `config.py` | `get_config(stage)` — stage-aware (pretrain/sft/dpo) hyperparameters |
| `dataset.py` | `PackedCausalDataset` (pretrain), `ChatSFTDataset` (ChatML, assistant-only loss), `DPODataset`, collates, `sequence_logps` (memory-safe), ChatML helpers |
| `prepare_data.py` | Downloads HF sources, tokenizes, packs shards, builds SFT/DPO jsonl, writes `data/meta.json`, handcrafted persona seed |
| `train.py` | One loop, three stages; WarmupCosineScheduler, fp16 AMP, grad accumulation, clipping, checkpoint/resume, TensorBoard |
| `chat.py` | Persona chat CLI + `generate()` (top-p, repetition penalty, KV cache, history rolling) |
| `evaluate.py` | Val loss/perplexity + sample generations |
| `diagnose_model.py` | Loads latest ckpt; prints top-5 token predictions + entropy + samples |

Everything from the old pipeline (BilingualDataset, greedy/beam decode, CER/WER/BLEU,
BanglaNMT, `[SOS]/[EOS]/[PAD]` pair logic) is gone.

---

## 4. Data pipeline (prepare_data.py)

Run once on the training machine — **no local data files needed**:

```
python prepare_data.py --stage all     # or --stage pretrain / sft / dpo separately
```

Artifacts written under `data/`:
`pretrain_train_shard_*.npy`, `pretrain_val_shard_*.npy` (uint16, 128M tokens/shard),
`sft_train.jsonl`, `sft_val.jsonl`, `dpo_train.jsonl`, `dpo_val.jsonl`,
`tokenizer.json`, `meta.json` (special token ids + stats).

### Pretrain sources (verified HF ids, token budgets)
| Source | HF id | Budget | Notes |
|---|---|---|---|
| TinyStories | `roneneldan/TinyStories` | 1.2B tokens | coherent short narrative |
| Poetry | `biglam/gutenberg-poetry-corpus` | 250M tokens | 3M lines grouped back into poems by consecutive `gutenberg_id` |
| Quotes | `Abirate/english_quotes` | 5M tokens | goodreads quotes |

Total ≈ 1.45B tokens → ≈ **22k optimizer steps** at batch 16 × accum 4 × seq 1024.
Validation = last 1% (capped at 8M tokens). Docs are EOS-separated, block-shuffled, packed.

### SFT sources
- `HuggingFaceTB/smoltalk` config `everyday-conversations` (2,260 convs — verified)
- `Cynaptics/persona-chat` (20k convs; persona facts → system, dialogue alternating roles)
- `facebook/empathetic_dialogues` — **best-effort, auto-skipped** on `datasets ≥ 3`
  (script-based datasets are no longer supported; see findings §6)
- **Handcrafted persona seed** (12 conversations written for this project): feeling low,
  can't sleep, exam fear, failure, loneliness, poem on request, tiny story on request,
  gratitude, self-doubt, motivation. System prompt:

  > "You are Luna, a warm and gentle companion. You talk like a poet and a storyteller:
  > soft, vivid, encouraging. You keep replies short and human. When someone feels low,
  > you comfort them first, and if it helps, you offer a small verse or a tiny story.
  > You never lecture; you walk beside the user."

### DPO pairs
`chosen` = warm/empathetic/persona-consistent reply (persona seed, persona-chat reference,
empathetic utterances) vs `rejected` = generic flat template reply ("I'm sorry to hear that.
Try to stay positive." etc.). Cap 20k pairs. **Known limitation:** synthetic rejects teach
"avoid blandness"; see to-do §8 for replacing with model-generated pairs.

### Tokenizer
`HuggingFaceTB/SmolLM2-135M` tokenizer (verified: vocab 49,152; `<|im_start|>`=id 1,
`<|im_end|>`=id 2; `<endoftext>` absent → added locally by `ensure_special_tokens`).
`pad = eos = <|im_end|>` (padding is always right-side and loss-masked, so it is inert).
All `tokenizer.encode(..., add_special_tokens=False)` — no post-processor surprises.

---

## 5. Training stages (train.py)

```
python train.py --stage pretrain     # ~1.5-2.5B tokens ≈ 1-2 days on 2060S (est. 15-25k tok/s)
python train.py --stage sft          # lr 2e-5, 2 epochs, init from weights/pretrain_best.pt
python train.py --stage dpo          # lr 5e-6, beta 0.1, init from weights/sft_best.pt
python chat.py --checkpoint weights/sft_best.pt
python evaluate.py --checkpoint weights/sft_best.pt --stage sft
python diagnose_model.py
```

| Stage | seq | batch | accum | lr | →min | warmup | epochs | wd | clip | notes |
|---|---|---|---|---|---|---|---|---|---|---|
| pretrain | 1024 | 16 | 4 | 3e-4 | 10% | 2000 | 1 | 0.1 | 1.0 | AdamW betas (0.9, 0.95); wd only on ≥2D params |
| sft | 1024 | 8 | 4 | 2e-5 | 10% | 200 | 2 | 0.1 | 1.0 | ChatML; loss only on assistant tokens |
| dpo | 1024 | 1 | 8 | 5e-6 | 10% | 100 | 1 | 0.1 | 1.0 | beta 0.1; frozen ref model |

Key mechanics:
- **Checkpointing** every `checkpoint_interval` (2000) steps + epoch end; `*_best.pt` saved
  only on val-loss improvement; resume via `get_latest_checkpoint` (handles `torch.compile`
  `_orig_mod.` prefix both ways; skips mid-epoch batches on resume).
- **DPO**: chosen+rejected concatenated into one forward; per-sequence logps computed by
  `sequence_logps` — chunked fused `F.cross_entropy` so a full `[seq, vocab]` fp32
  log-softmax is never materialized (fits 8 GB). Metrics logged: dpo accuracy, margin.
- **fp16 only** (Turing); `autocast("cuda")` + `GradScaler("cuda")`.
- `torch.compile` on by default (`config["compile"]`); set False if it misbehaves on the box.
- **Pilot first:** run ~200M tokens (~2-3 h) to validate the loss curve before the long run.

---

## 6. Findings from verification (all executed locally in a throwaway CPU venv)

Verified with torch 2.15.0+cpu, tokenizers 0.23.3, datasets 5.2.0:

1. **Params measured**: 134,515,008 (total, tied) / 106,203,456 (non-embedding).
   `model_param_count()` in config.py is off by the norm weights (~34,560) — cosmetic only.
2. **KV-cache exactness**: full-sequence forward vs cached incremental decoding →
   max abs diff **0.0** after fix F1 below.
3. **All three stages train**: pretrain (val loss ↓), SFT (assistant-masked loss correct —
   supervised span decoded as `"assistant\n<content>\n"`), DPO (loss starts 0.776 → 0.693
   = ln 2, the exact expected DPO value at init; acc/margin logged).
4. **Resume works** for every stage (scheduler + scaler + optimizer state + batch skip).
5. **Tokenizer facts**: SmolLM2 tokenizer has no `<endoftext>`; ids 1/2 are the ChatML tokens;
   per-message ChatML encoding is safe (special tokens are added tokens → text splits cleanly).
6. **`facebook/empathetic_dialogues` cannot load on `datasets ≥ 3`** (script-based; error:
   "Dataset scripts are no longer supported"). The pipeline skips it gracefully. A direct-CSV
   loader or parquet mirror is a future improvement.
7. **Dataset ids verified against the HF API**: roneneldan/TinyStories,
   biglam/gutenberg-poetry-corpus, Abirate/english_quotes, HuggingFaceTB/smoltalk
   (everyday-conversations), Cynaptics/persona-chat.

### Bugs found and fixed during verification
- **F1 (real bug)**: attention with a KV cache and >1 new token per step had no mask →
  new tokens attended to *future* tokens. Fixed with an explicit positional mask
  (`model.py` Attention.forward). Single-token decode was never affected.
- **F2**: `collate_dpo` padded chosen/rejected to their own max lengths; DPO concatenates
  them along batch → shape mismatch. Fixed: one common max length.
- **F3**: SFT writer dumped bare message lists; reader expects `{"messages": [...]}`.
- **F4**: pretrain val-split floor (2M tokens) swallowed everything when data was small.
- **F5**: `build_sft`/`build_dpo` ignored the configured `data_dir`; now take `data_dir`.
- **F6**: `@torch.no_grad()` decorated the whole policy+ref logp helper → DPO had no
  gradients. no-grad now wraps only the frozen reference forward.
- **F7**: `config["beta"]` KeyError if a hand-edited config omitted it → `config.get("beta", 0.1)`.
- **F8**: Windows console `UnicodeEncodeError` when printing model output →
  `sys.stdout.reconfigure(errors="replace")` in all entry-point files.

---

## 7. Context length — current behavior and options

- **Hard limit: 2048 tokens** (`max_seq_len`, the RoPE table). Everything counts:
  system prompt (~60 tok), each turn (~40–80 tok), plus reserved `max_new_tokens` (256).
- **Practical sweet spot: ~1024** — SFT trained at seq 1024; RoPE was never fine-tuned past it.
- **When full**: `generate()` silently drops the oldest user/assistant turns (system always
  kept), re-tokenizes, continues. No error. Luna "forgets" old topics, keeps personality.
- **To go longer**: (a) cheap: SFT at seq 2048 (needs ~2× activation memory); (b) full path to
  10k: `rope_base 10000 → 50000–100000` (SmolLM2's own 8192-ctx trick) + a long-context
  fine-tune stage (training at 10k on a 2060S would need gradient checkpointing);
  (c) zero-training: rolling summary line in the system prompt. KV cache at 10k ≈ 230 MB
  (3 kv-heads × 64 head_dim × 30 layers, fp16) — inference memory is not the problem;
  training-length generalization is.

## 8. To-do

**Before the long pretrain**
- [ ] Set up the GPU box env: Python 3.11 + `uv` venv; install torch (CUDA build — Turing
      works with cu121+), `datasets`, `tokenizers`, `tensorboard`, `tqdm`, `torchmetrics`.
- [ ] `python prepare_data.py --stage all` (≈ downloads a few GB; TinyStories is the big one).
- [ ] Pilot run: ~200M tokens (~2-3 h) — check loss ↓ from ~10.8 (ln 49152) smoothly,
      no NaN spikes, throughput estimate for the full budget.
- [ ] If OOM at batch 16: drop to 8 and raise `grad_accum` to 8 (same effective batch).

**Full training**
- [ ] Pretrain 1.45B tokens (~22k steps). Monitor val loss; target well under ~3.5.
- [ ] SFT (2 epochs). Check the 12 persona-seed replies by hand after each epoch
      (train.py prints a sample; also run `chat.py`).
- [ ] DPO (~1-2 h). Watch `dpo accuracy` rise above 0.5 and margin grow; if chosen/rejected
      rewards both collapse or accuracy stays 50%, lower beta or lr.

**Afterwards / improvements**
- [ ] Replace synthetic DPO rejects with real pairs: generate flat vs warm replies with a
      bigger model (even locally via SmolLM2-1.7B-Instruct or an API) for ~10-20k prompts
      in the "feeling low / celebrating / asking for a poem" space.
- [ ] Eject weights to HF format (`transformers` `LlamaForCausalLM`-compatible config) for
      sharing/inference with other tools.
- [ ] Empathetic dialogues via direct CSV (parquet mirror or fbaipublicfiles CSV) to enrich SFT.
- [ ] Long-context options from §7 if memory beyond rolling-off is ever wanted.
- [ ] Optional: `evaluate.py` persona vibe-check suite (fixed emotional prompts + heuristics).

## 9. Reading list (maps 1:1 to the code)

1. **SmolLM2 paper** — arXiv 2502.02737 (the whole recipe, short)
2. SmolLM/SmolLM2 build blog posts — huggingface.co/blog
3. Karpathy — "Let's build GPT" + nanoGPT `prepare.py` (packing/packed causal LM)
4. RoPE — Su et al. 2021 (`model.py` RotaryEmbedding)
5. RMSNorm — Zhang & Sennrich 2019 (`RMSNorm`)
6. SwiGLU — Shazeer 2020, "GLU Variants Improve Transformer" (`MLP`)
7. GQA — Ainslie et al. 2023 (`n_kv_heads`)
8. DPO — Rafailov et al. 2023, §4 (`train.py` dpo path)

## 10. Notes on the persona name

"Luna" was chosen to match the comfort-in-the-dark-hours theme, to give the model a stable
identity anchor across seed data/system prompt/DPO pairs, and for its neutral warmth.
To rename: change `PERSONA_SYSTEM` (+ seed texts) in `prepare_data.py` and `chat.py`,
then re-run `prepare_data.py` before training.
