import torch
import torch.nn as nn
import math

class InputEmbedding(nn.Module):
    def __init__(self, d_model:int,vocab_size:int):
        super().__init__()
        self.d_model = d_model
        self.vocab_size = vocab_size
        self.embedding = nn.Embedding(vocab_size, d_model)

    def forward(self, x):
        return self.embedding(x) * math.sqrt(self.d_model)
    

class PositionalEncoding(nn.Module):
    def __init__(self, d_model:int,seq_len:int,dropout):
        super().__init__()
        self.d_model = d_model
        self.seq_len = seq_len
        self.dropout = nn.Dropout(p=dropout)

        # Create a matrix of shape (seq_len, d_model) with positional encodings
        pe = torch.zeros(seq_len,d_model)

        # Calculate the positional encodings
        position = torch.arange(0, seq_len, dtype=torch.float).unsqueeze(1) # (seq_len, 1)
        div_term = torch.exp(torch.arange(0,d_model,2, dtype=torch.float) * (-math.log(10000.0) / d_model))  # (d_model/2,)

        # position * div_term → shape: (seq_len, d_model // 2) (Broadcasting)

        pe[:,0::2] = torch.sin(position * div_term)  # even indices
        pe[:,1::2] = torch.cos(position * div_term)  # odd indices

        pe = pe.unsqueeze(0)  # Add batch dimension
        self.register_buffer('pe', pe)
    def forward(self, x):
        # Add positional encodings to the input tensor
        x = x + (self.pe[:, :x.size(1),:]) #.requires_grad(False)  # Ensure the positional encoding matches the input sequence length
        return self.dropout(x)
    
class LayerNormalization(nn.Module):
    def __init__(self, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.alpha = nn.Parameter(torch.ones(1)) #Multiplier
        self.beta = nn.Parameter(torch.zeros(1)) #Adder
    def forward(self, x):
        mean = x.mean(dim = -1,keepdim=True) #(batch_size=32, seq_len=50, d_model=512)
        std = x.std(dim = -1, keepdim=True)
        return self.alpha * (x - mean) / (std + self.eps) + self.beta

class FeedForward(nn.Module):
    def __init__(self, d_model:int, d_ff:int, dropout:float):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x-> (batch_size, seq_len, d_model) -> (batch_size, seq_len, d_ff) -> (batch_size, seq_len, d_model)
        x = self.linear1(x)
        x = torch.relu(x)
        x = self.dropout(x)
        x = self.linear2(x)
        return x
    

class MultiHeadAttention(nn.Module):
    def __init__(self,d_model:int,h:int,dropout):
        super().__init__()
        self.d_model = d_model
        self.h = h
        assert d_model % h == 0, "d_model must be divisible by h"
        self.d_k = d_model // h

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
    
    @staticmethod
    def attention(query, key, value, mask,dropout):
        # Calculate the attention scores
        # for ever batch,seq_len the matrix multiplication is done between query and key
        scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(query.size(-1)) # (batch_size, h, seq_len, seq_len)

        if mask is not None:
            # Apply the mask to the scores
            scores = scores.masked_fill(mask == 0, float('-inf'))
        # Apply softmax to get attention weights
        attn_weights = torch.softmax(scores, dim=-1)
        # Apply dropout to the attention weights
        if dropout is not None:
            attn_weights = dropout(attn_weights)
        
        #attn_weights _> (batch_size, h, seq_len, seq_len) and output -> (batch_size, h, seq_len, d_k)
        return attn_weights, torch.matmul(attn_weights, value) 

    def forward(self, q, k, v, mask=None):

        query = self.W_q(q)  # (batch_size, seq_len, d_model)
        key = self.W_k(k)    # (batch_size, seq_len, d_model)
        value = self.W_v(v)   # (batch_size, seq_len, d_model)

        # Reshape to (batch_size, seq_len, h, d_k) and then permute to (batch_size, h, seq_len, d_k)
        query = query.view(query.shape[0], query.shape[1], self.h, self.d_k).transpose(1, 2)
        key = key.view(key.shape[0], key.shape[1], self.h, self.d_k).transpose(1, 2)
        value = value.view(value.shape[0], value.shape[1], self.h, self.d_k).transpose(1, 2)

        # Apply attention
        self.attention_scores, output = self.attention(query, key, value, mask, self.dropout)

        # Reshape output back to (batch_size, seq_len, d_model)
        output = output.transpose(1,2).contiguous().view(output.shape[0], -1, self.h * self.d_k)
        # Apply the final linear transformation
        output = self.W_o(output)

        return output

class ResidualConnection(nn.Module):
    def __init__(self, dropout:float):
        super().__init__()
        self.dropout = nn.Dropout(dropout)  
        self.norm = LayerNormalization()
    
    def forward(self, x, sublayer):
        # # Apply the sublayer (e.g., attention or feed-forward)
        # sublayer_output = sublayer(x)
        # # Add the residual connection
        # x = x + self.dropout(sublayer_output)
        # # Normalize the output
        # return self.norm(x)
        return x + self.dropout(sublayer(self.norm(x)))
    
class EncoderBlock(nn.Module):
    def __init__(self,self_attention:MultiHeadAttention, feed_forward:FeedForward, dropout:float):
        super().__init__()
        self.self_attention = self_attention
        self.feed_forward = feed_forward
        self.residual_connections = nn.ModuleList([ResidualConnection(dropout) for _ in range(2)])

    def forward(self,x,src_mask):
        # Apply self-attenntion with residual layers
        x = self.residual_connections[0](x, lambda x: self.self_attention(x, x, x, src_mask))
        # Apply feed-forward with residual layers
        x = self.residual_connections[1](x, self.feed_forward)
        return x

class Encoder(nn.Module):
    def __init__(self,layers:nn.ModuleList):
        super().__init__()
        self.layers = layers
        self.norm = LayerNormalization()
    
    def forward(self, x, src_mask):
        for layer in self.layers:
            x = layer(x, src_mask)
        return self.norm(x)

class DecoderBlock(nn.Module):
    def __init__(self,self_attention:MultiHeadAttention, cross_attention:MultiHeadAttention, feed_forward:FeedForward, dropout:float):
        super().__init__()
        self.self_attention = self_attention
        self.cross_attention = cross_attention
        self.feed_forward = feed_forward
        self.residual_connections = nn.ModuleList([ResidualConnection(dropout) for _ in range(3)])
    
    def forward(self,x, memory, src_mask, tgt_mask):
        # Apply self-attention with residual layers
        x = self.residual_connections[0](x, lambda x: self.self_attention(x, x, x, tgt_mask))
        # Apply cross-attention with residual layers
        x = self.residual_connections[1](x, lambda x: self.cross_attention(x, memory, memory, src_mask)) #memory is the encoder output
        # Apply feed-forward with residual layers
        x = self.residual_connections[2](x, self.feed_forward)
        return x

class Decoder(nn.Module):
    def __init__(self,layers:nn.ModuleList):
        super().__init__()
        self.layers = layers
        self.norm = LayerNormalization()
    
    def forward(self, x, memory, src_mask, tgt_mask):
        for layer in self.layers:
            x = layer(x, memory, src_mask, tgt_mask)
        return self.norm(x)


class Projection(nn.Module):
    def __init__(self, d_model:int, vocab_size:int):
        super().__init__()
        self.linear = nn.Linear(d_model, vocab_size)
    
    def forward(self, x):
        # x -> (batch_size, seq_len, d_model) -> (batch_size, seq_len, vocab_size)
        return torch.log_softmax(self.linear(x),dim = -1)

class Transformer(nn.Module):
    def __init__(self,encoder:Encoder,decoder:Decoder,projection:Projection,src_embd:InputEmbedding,tgt_embd:InputEmbedding,src_pos:PositionalEncoding,tgt_pos:PositionalEncoding):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.projection = projection
        self.src_embd = src_embd
        self.tgt_embd = tgt_embd
        self.src_pos = src_pos
        self.tgt_pos = tgt_pos
    
    def encode(self, src, src_mask):
        # src -> (batch_size, seq_len)
        src = self.src_embd(src)
        src = self.src_pos(src)
        # src -> (batch_size, seq_len, d_model)
        return self.encoder(src, src_mask)
    def decode(self,tgt,memory, src_mask, tgt_mask):
        # tgt -> (batch_size, seq_len)
        tgt = self.tgt_embd(tgt)
        tgt = self.tgt_pos(tgt)
        # tgt -> (batch_size, seq_len, d_model)
        return self.decoder(tgt, memory, src_mask, tgt_mask)

    def project(self, x):
        # x -> (batch_size, seq_len, d_model) -> (batch_size, seq_len, vocab_size)
        return self.projection(x)

def buildTransfomer(src_vocab_size:int,tgt_vocab_size:int,src_seq_len:int,tgt_seq_len:int,d_model:int = 512,
                    N:int = 6,h:int = 8 ,d_ff:int = 2048,dropout:float = 0.1):
    # Input Embeddings
    src_embd = InputEmbedding(d_model, src_vocab_size)
    tgt_embd = InputEmbedding(d_model, tgt_vocab_size)

    # Positional Encodings
    src_pos = PositionalEncoding(d_model, src_seq_len, dropout)
    tgt_pos = PositionalEncoding(d_model, tgt_seq_len, dropout)

    # Create encoder layers
    encoder_layers = nn.ModuleList([
        EncoderBlock(
            self_attention=MultiHeadAttention(d_model, h, dropout),
            feed_forward=FeedForward(d_model, d_ff, dropout),
            dropout=dropout
        ) for _ in range(N)
    ])

    # Create decoder layers
    decoder_layers = nn.ModuleList([
        DecoderBlock(
            self_attention=MultiHeadAttention(d_model, h, dropout),
            cross_attention=MultiHeadAttention(d_model, h, dropout),
            feed_forward=FeedForward(d_model, d_ff, dropout),
            dropout=dropout
        ) for _ in range(N)
    ])

    # Create encoder and decoder
    encoder = Encoder(encoder_layers)
    decoder = Decoder(decoder_layers)

    # Create projection layer
    projection = Projection(d_model, tgt_vocab_size)

    # Create the Transformer model
    transformer = Transformer(
        encoder=encoder,
        decoder=decoder,
        projection=projection,
        src_embd=src_embd,
        tgt_embd=tgt_embd,
        src_pos=src_pos,
        tgt_pos=tgt_pos
    )

    # Initialize parameters
    for p in transformer.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)
    
    return transformer
