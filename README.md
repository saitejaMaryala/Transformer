# Transformer Implementation in PyTorch

This repository contains a complete, from-scratch implementation of the Transformer architecture (as introduced in the paper *"Attention Is All You Need"*) using PyTorch. The project is configured by default to train a bilingual machine translation model (English to Italian) using the `opus_books` dataset.

## Project Structure

- `model.py`: Core architecture implementation. Includes implementations of Multi-Head Attention, Positional Encoding, Encoder/Decoder blocks, and Feed-Forward networks.
- `train.py`: The main training script. Handles dataset loading, WordLevel tokenizer training, model initialization, the training loop, multi-GPU support (`DataParallel`), and Tensorboard logging.
- `dataset.py`: Contains the `BilingualDataset` class for handling sequence padding, batching, and generating encoder/decoder masks (including causal masks).
- `config.py`: Configuration dictionaries containing hyperparameters, target languages, and file paths.

## Requirements

Install the required dependencies from `requirements.txt`:

```bash
pip install -r requirements.txt
```

Required packages include `torch`, `datasets`, `tokenizers`, `tqdm`, and `tensorboard`.

## Usage

To start training the Transformer model, run:

```bash
python train.py
```

### Configuration Settings
You can tweak the hyperparameters and training configurations directly in `config.py`. Standard defaults include:
- `batch_size`: 64
- `d_model`: 512 (Embedding size)
- `seq_len`: 350
- `lang_src` & `lang_tgt`: Source and target languages (Default `en` to `it`)
- `num_epochs`: 10

### Monitoring Training
Training loss and global steps are logged utilizing Tensorboard. To view the dashboard, start the server pointing to the output directory:

```bash
tensorboard --logdir runs/
```

## Features

- Complete Transformer architecture built natively in PyTorch.
- Custom WordLevel tokenizer trained dynamically on the translation dataset.
- Automatic device fallback with Multi-GPU training support using `nn.DataParallel`.
- Model checkpointing allowing resumption of interrupted training runs.
