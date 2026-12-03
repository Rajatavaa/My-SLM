from pathlib import Path


def get_config():
    return {
        # ---- dataset / data pipeline ----
        "datasource": "tinystories",
        "vocab_size": 30000,
        "seq_len": 256,
        "max_dataset_size": 500000,
        # ---- model architecture (all REQUIRED by transformer_work) ----
        "d_model": 512,
        "N": 6,
        "h": 8,
        "dropout": 0.1,
        "d_ff": 2048,
        # ---- optimization ----
        "batch_size": 32,
        "gradient_accumulation": 4,
        "lr": 3e-4,
        "warmup_steps": 2000,
        "total_training_steps": 400000,
        "num_epochs": 20,
        # ---- checkpointing / logging ----
        "save_folder": "weights",
        "model_folder": "weights",
        "experiment_name": "runs/tmodel",
        "tokenizer_file": "tokenizer.json",
        "model_basename": "slm_model",
        "preload": "",
        "checkpoint_interval": 5000,
    }


def get_weights_file_path(config, epoch: str):
    epoch_path = Path(epoch)

    # If an absolute path is provided, respect it as-is.
    if epoch_path.is_absolute():
        return str(epoch_path)

    model_folder = f"{config['datasource']}_{config['model_folder']}"

    # Ensure the filename includes the model basename and .pt suffix
    filename = epoch
    if not filename.startswith(config["model_basename"]):
        filename = f"{config['model_basename']}{filename}"
    if not filename.endswith(".pt"):
        filename = f"{filename}.pt"

    return str(Path(".") / model_folder / filename)
