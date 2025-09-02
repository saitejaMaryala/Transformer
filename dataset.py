import torch
import torch.nn as nn
from torch.utils.data import random_split, DataLoader, Dataset


class BilingualDataset(Dataset):
    def __init__(self, ds_raw, tokenizer_src, tokenizer_tgt, lang_src, lang_tgt, seq_len):
        self.ds_raw = ds_raw
        self.tokenizer_src = tokenizer_src
        self.tokenizer_tgt = tokenizer_tgt
        self.lang_src = lang_src
        self.lang_tgt = lang_tgt
        self.seq_len = seq_len

        self.sos_token = torch.tensor([tokenizer_src.token_to_id("[SOS]")], dtype=torch.int64)
        self.eos_token = torch.tensor([tokenizer_src.token_to_id("[EOS]")], dtype=torch.int64)
        self.pad_token = torch.tensor([tokenizer_src.token_to_id("[PAD]")], dtype=torch.int64)

    def __len__(self):  
        return len(self.ds_raw)
    
    def __getitem__(self, idx):
        item = self.ds_raw[idx]
        src_text = item['translation'][self.lang_src]
        tgt_text = item['translation'][self.lang_tgt]

        enc_input_tokens = self.tokenizer_src.encode(src_text).ids
        dec_output_tokens = self.tokenizer_tgt.encode(tgt_text).ids

        enc_padding_length = self.seq_len - len(enc_input_tokens) - 2  # -2 for [SOS] and [EOS]
        dec_padding_length = self.seq_len - len(dec_output_tokens) - 1  # -1 for [EOS]

        if enc_padding_length < 0 or dec_padding_length < 0:
            raise ValueError("Input sequence is longer than the maximum sequence length.")
        
        encoder_input = torch.cat(
            [
                self.sos_token, 
                torch.tensor(enc_input_tokens, dtype=torch.int64), 
                self.eos_token, 
                torch.tensor([self.pad_token] * enc_padding_length, dtype=torch.int64)
            ]
        )

        decoder_input = torch.cat(
            [
                torch.tensor(dec_output_tokens, dtype=torch.int64), 
                self.eos_token, 
                torch.tensor([self.pad_token] * dec_padding_length, dtype=torch.int64)
            ]
        )

        label = torch.cat(
            [
                torch.tensor(dec_output_tokens, dtype=torch.int64), 
                self.eos_token, 
                torch.tensor([self.pad_token] * dec_padding_length, dtype=torch.int64)
            ]
        )

        assert encoder_input.size(0) == self.seq_len, "Encoder input length mismatch."
        assert decoder_input.size(0) == self.seq_len, "Decoder output length mismatch."
        assert label.size(0) == self.seq_len, "Label length mismatch."

        return {
            'encoder_input': encoder_input,
            'decoder_input': decoder_input,
            'label': label,
            'encoder_mask':(encoder_input != self.pad_token).unsqueeze(0).unsqueeze(0).int(), #(1,1, self.seq_len)
            'decoder_mask': (decoder_input != self.pad_token).unsqueeze(0).unsqueeze(0).int() & casual_mask(decoder_input.size(0)),  #(1,1, self.seq_len) & (1,seq_len, seq_len)
            'src_text': src_text,
            'tgt_text': tgt_text
        }


def casual_mask(size):
    mask = torch.triu(torch.ones(1,size, size), diagonal=1).int()
    return mask == 0