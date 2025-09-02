import torch
import torch.nn as nn
from torch.utils.data import random_split, DataLoader, Dataset

from datasets import load_dataset
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.trainers import WordLevelTrainer
from tokenizers.pre_tokenizers import Whitespace
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from dataset import BilingualDataset,casual_mask
from model import buildTransfomer
from config import get_config, get_weights_path

import warnings
from pathlib import Path

def get_all_sentences(ds, lang):
    for item in ds:
        yield item['translation'][lang]

def get_or_build_tokenizer(config, ds, lang):
    tokenizer_path = Path(config['tokenizer_file'].format(lang))
    if not Path.exists(tokenizer_path):
        # Most code taken from: https://huggingface.co/docs/tokenizers/quicktour
        tokenizer = Tokenizer(WordLevel(unk_token="[UNK]"))
        tokenizer.pre_tokenizer = Whitespace()
        trainer = WordLevelTrainer(special_tokens=["[UNK]", "[PAD]", "[SOS]", "[EOS]"], min_frequency=2)
        tokenizer.train_from_iterator(get_all_sentences(ds, lang), trainer=trainer)
        tokenizer.save(str(tokenizer_path))
    else:
        tokenizer = Tokenizer.from_file(str(tokenizer_path))
    return tokenizer

def get_ds(config):
    # It only has the train split, so we divide it overselves
    ds_raw = ds_raw = load_dataset('opus_books', f"{config['lang_src']}-{config['lang_tgt']}", split='train')

    # Build tokenizers
    tokenizer_src = get_or_build_tokenizer(config, ds_raw, config['lang_src'])
    tokenizer_tgt = get_or_build_tokenizer(config, ds_raw, config['lang_tgt'])

    # Keep 90% for training, 10% for validation
    train_ds_size = int(0.9 * len(ds_raw))
    val_ds_size = len(ds_raw) - train_ds_size
    train_ds_raw, val_ds_raw = random_split(ds_raw, [train_ds_size, val_ds_size])

    train_ds = BilingualDataset(train_ds_raw, tokenizer_src, tokenizer_tgt, config['lang_src'], config['lang_tgt'], config['seq_len'])
    val_ds = BilingualDataset(val_ds_raw, tokenizer_src, tokenizer_tgt, config['lang_src'], config['lang_tgt'], config['seq_len'])

    max_src_len = max(len(item['translation'][config['lang_src']]) for item in ds_raw)
    max_tgt_len = max(len(item['translation'][config['lang_tgt']]) for item in ds_raw)

    print(f"Max source length: {max_src_len}")
    print(f"Max target length: {max_tgt_len}")

    train_dataloader = DataLoader(train_ds, batch_size=config['batch_size'], shuffle=True)
    val_dataloader = DataLoader(val_ds, batch_size=1, shuffle=False)
    return train_dataloader, val_dataloader, tokenizer_src, tokenizer_tgt

def get_model(config, vocab_src_len, vocab_tgt_len):
    model = buildTransfomer(
        src_vocab_size=vocab_src_len,
        tgt_vocab_size=vocab_tgt_len,
        src_seq_len = config['seq_len'],
        tgt_seq_len = config['seq_len'],
        d_model=config['d_model'],
    )
    return model

def train(config):
    # Check if multiple GPUs are available
    if torch.cuda.device_count() > 1:
        device = torch.device("cuda")
        print(f"Using {torch.cuda.device_count()} GPUs")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {device}")

    Path(config['model_folder']).mkdir(parents=True, exist_ok=True)

    train_dataloader, val_dataloader, tokenizer_src, tokenizer_tgt = get_ds(config)
    model = get_model(config, tokenizer_src.get_vocab_size(), tokenizer_tgt.get_vocab_size())
    
    # Wrap model in DataParallel before moving to device
    if torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)
    model = model.to(device)

    writer = SummaryWriter(config['experiment_name'])

    optimizer = torch.optim.Adam(model.parameters(), lr=config['lr'], eps=1e-9)

    initial_epoch = 0
    global_step = 0
    if config['preload'] is not None:
        model_filename = get_weights_path(config, config['preload'])
        print(f"Loading model from {model_filename}")
        state = torch.load(model_filename, map_location=device)
        initial_epoch = state['epoch']
        global_step = state['global_step']
        # Handle loading state dict for DataParallel model
        if torch.cuda.device_count() > 1:
            model.module.load_state_dict(state['model_state_dict'])
        else:
            model.load_state_dict(state['model_state_dict'])
        optimizer.load_state_dict(state['optimizer_state_dict'])

    loss_fn = nn.CrossEntropyLoss(ignore_index=tokenizer_tgt.token_to_id("[PAD]"),label_smoothing=0.1)

    for epoch in range(initial_epoch, config['num_epochs']):
        model.train()
        batch_iterator = tqdm(train_dataloader, desc=f"Epoch {epoch}")

        for batch in batch_iterator:
            encoder_input = batch['encoder_input'].to(device) #(B,seq_len)
            decoder_input = batch['decoder_input'].to(device) #(B,seq_len)
            encoder_mask = batch['encoder_mask'].to(device) #(B,1,1,seq_len)
            decoder_mask = batch['decoder_mask'].to(device) # (B,1,seq_len,seq_len)

            #run the tensor through the model
            encoder_output = model.encode(encoder_input, encoder_mask)
            decoder_output = model.decode(decoder_input, encoder_output, encoder_mask, decoder_mask)
            proj_output = model.projection(decoder_output)  # (B,seq_len,vocab_size)

            label = batch['label'].to(device) # (B,seq_len)

            # Compute the loss
            # (B,seq_len,vocab_size) -> (B*seq_len,vocab_size)
            loss = loss_fn(proj_output.view(-1,tokenizer_tgt.get_vocab_size()), label.view(-1))
            batch_iterator.set_postfix({f"loss":f"{loss.item():.4f}"})

            # log the loss
            writer.add_scalar("Loss/train", loss.item(), global_step)
            writer.flush()

            #Backpropagation
            loss.backward()

            # Update the weights
            optimizer.step()
            optimizer.zero_grad()
            global_step += 1
        
        # Save the model
        model_filename = get_weights_path(config, epoch) 
        torch.save({
            'epoch': epoch + 1,
            'global_step': global_step,
            'model_state_dict': model.module.state_dict() if torch.cuda.device_count() > 1 else model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
        }, model_filename)
        
if __name__ == "__main__":
    config = get_config()
    warnings.filterwarnings("ignore")
    train(config)
    
    # To run the training, use:
    # python train.py
    # To run the training with a specific configuration, use:
    # python train.py --config your_config.json




