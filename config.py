def get_config(stage: str = "pretrain") -> dict:
    model_cfg = {
        # SmolLM2-135M class: d_model 576, 30 layers, 9 heads (GQA 3 kv-heads),
        # SwiGLU intermediate 1536, tied embeddings -> ~134.5M params
        "vocab_size": 49152,
        "d_model": 576,
        "n_layers": 30,
        "n_heads": 9,
        "n_kv_heads": 3,
        "d_ff": 1536,
        "max_seq_len": 2048,
        "rope_base": 10000.0,
        "dropout": 0.0,
    }

    shared = {
        "stage": stage,
        "tokenizer_id": "HuggingFaceTB/SmolLM2-135M",
        "tokenizer_file": "data/tokenizer.json",
        "meta_file": "data/meta.json",
        "data_dir": "data",
        "weights_dir": "weights",
        "runs_dir": "runs",
        "compile": True,
        "seed": 42,
        "checkpoint_interval": 2000,
        "val_interval": 2000,
        "num_workers_pretrain": 2,
        "max_seq_len": model_cfg["max_seq_len"],
    }

    stage_cfgs = {
        "pretrain": {
            "seq_len": 1024,
            "batch_size": 16,
            "grad_accum": 4,
            "lr": 3e-4,
            "min_lr_ratio": 0.1,
            "warmup_steps": 2000,
            "grad_clip": 1.0,
            "weight_decay": 0.1,
            "betas": (0.9, 0.95),
            "epochs": 1,
            "init_from": "",
        },
        "sft": {
            "seq_len": 1024,
            "batch_size": 8,
            "grad_accum": 4,
            "lr": 2e-5,
            "min_lr_ratio": 0.1,
            "warmup_steps": 200,
            "grad_clip": 1.0,
            "weight_decay": 0.1,
            "betas": (0.9, 0.95),
            "epochs": 2,
            "init_from": "weights/pretrain_best.pt",
        },
        "dpo": {
            "seq_len": 1024,
            "batch_size": 1,
            "grad_accum": 8,
            "lr": 5e-6,
            "min_lr_ratio": 0.1,
            "warmup_steps": 100,
            "grad_clip": 1.0,
            "weight_decay": 0.1,
            "betas": (0.9, 0.95),
            "epochs": 1,
            "beta": 0.1,
            "init_from": "weights/sft_best.pt",
        },
    }

    config = {**shared, **model_cfg, **stage_cfgs[stage]}
    return config


def model_param_count(config: dict) -> int:
    d = config["d_model"]
    hd = d // config["n_heads"]
    kv = config["n_kv_heads"]
    per_layer = (
        d * config["n_heads"] * hd          # q_proj
        + d * kv * hd                       # k_proj
        + d * kv * hd                       # v_proj
        + config["n_heads"] * hd * d        # o_proj
        + 3 * d * config["d_ff"]            # gate, up, down
    )
    return config["n_layers"] * per_layer + d * config["vocab_size"] + 2 * d
