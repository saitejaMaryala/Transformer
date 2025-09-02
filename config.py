from pathlib import Path

def get_config():
    return {
        "batch_size": 64,
        "num_epochs": 10,
        "seq_len": 350,
        "d_model": 512,
        "lr": 0.0001,
        "lang_src": "en",
        "lang_tgt": "it",
        "model_folder": "weights",
        "model_basename": "tmodel_",
        "preload":None,
        "experiment_name": "runs/tmodel",
        "tokenizer_file": "tokenizers_{0}.json",
    }

def get_weights_path(config, epoch=None):
    model_folder = config['model_folder']
    model_basename = config['model_basename']
    model_filename = f"{model_basename}{epoch}.pt" if epoch is not None else f"{model_basename}latest.pt"
    return str(Path('.')/model_folder/model_filename)
