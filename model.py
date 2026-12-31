"""
GPT From Your Own Layers: Tiny Shakespeare

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - load_data
import os
import tempfile
import urllib.request
from pathlib import Path
import torch


def _load_file():
    path = Path(tempfile.gettempdir()) / "tinyshakespeare.txt"
    if not path.exists():
        tmp = path.with_suffix('.part')
        urllib.request.urlretrieve("https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
                                   tmp)
        tmp.replace(path)
    with open(path) as f:
        return f.read()


def load_data(train_frac=0.9):
    """Return (chars, encode, decode, train_data, val_data) for Tiny Shakespeare, one id per character."""
    corpus = _load_file()
    chars = sorted(set(corpus))

    idx_to_token = chars
    token_to_idx = {token: idx for idx, token in enumerate(idx_to_token)}

    def encode(s: str) -> list[int]:
        return [token_to_idx[c] for c in s]

    def decode(idx: list[int]) -> str:
        return "".join([idx_to_token[id] for id in idx])

    bound = int(len(corpus) * train_frac)
    data = torch.tensor(encode(corpus), dtype=torch.long)

    return chars, encode, decode, data[:bound], data[bound:]

# Step 2 - get_batch
import torch

def get_batch(data, block_size, batch_size, generator=None):
    """Random (batch_size, block_size) chunks x of data and their next-token targets y."""
    starts = torch.randint(len(data) - block_size,
                           (batch_size,), generator=generator)
    x = torch.stack([data[start:start+block_size] for start in starts])
    y = torch.stack([data[start+1:start+block_size+1] for start in starts])
    return x, y

# Step 3 - BigramLanguageModel
import torch
import torch.nn as nn
import torch.nn.functional as F

class BigramLanguageModel(nn.Module):
    def __init__(self, vocab_size):
        """One embedding table: row i holds the logits for the token after token i."""
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx, targets=None):
        """Return (logits of shape (B, T, vocab_size), loss or None)."""
        logits = self.token_embedding_table(idx)
        if targets is None:
            return logits, None
        else:
            B,T,V=logits.shape
            loss = F.cross_entropy(
                logits.contiguous().view(B*T, V),
                targets.contiguous().view(B*T)
            )
            return logits, loss

# Step 4 - generate
import torch
import torch.nn.functional as F

def generate(model, idx, max_new_tokens, block_size, generator=None):
    """Append max_new_tokens sampled tokens to idx (B, T)."""
    was_training = model.training
    model.eval()

    try:
        with torch.no_grad():
            for _ in range(max_new_tokens):
                context = idx[:, -block_size:]
                logits, _ = model(context)

                probs = F.softmax(logits[:, -1, :], dim=-1)
                next_id = torch.multinomial(
                    probs, num_samples=1, generator=generator
                )
                idx = torch.cat((idx, next_id), dim=1)

        return idx
    finally:
        model.train(was_training)

# Step 5 - train
import torch

def train(model, data, block_size, batch_size, steps, lr=1e-3, generator=None):
    """AdamW training on random batches; returns each step's loss as a float."""
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr
    )
    losses = []
    for _ in range(steps):
        xb, yb = get_batch(data,
                        block_size,
                        batch_size,
                        generator=generator)
        optimizer.zero_grad(set_to_none=True)
        logits, loss = model(xb, yb)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))
    return losses

# Step 6 - estimate_loss
import torch

def estimate_loss(model, splits, block_size, batch_size, eval_iters, generator=None):
    """Mean loss over eval_iters batches for each named split, in evaluation mode, as floats."""
    was_training = model.training
    model.eval()
    results = {}
    try:
        with torch.no_grad():
            for stage, data in splits.items():
                loss_total = 0
                for _ in range(eval_iters):
                    x, y = get_batch(
                        data,
                        block_size,
                        batch_size,
                        generator=generator
                    )
                    _, loss = model(x, y)
                    loss_total += loss.item()
                results[stage] = loss_total / eval_iters
        return results
    finally:
        model.train(was_training)

# Step 7 - average_past
import torch
import torch.nn.functional as F

def average_past(x):
    """Position t of the output is the mean of x[:, :t + 1], computed with a masked softmax and a matrix multiply."""
    T = x.shape[1]
    mask = ~torch.tril(torch.ones(T,T, device=x.device)).bool()
    scores = torch.zeros(T,T, device=x.device, dtype=x.dtype)
    scores = scores.masked_fill(mask, -torch.inf)
    weights = torch.softmax(scores, dim=-1)
    return weights @ x

# Step 8 - Head
import torch
import torch.nn as nn
import torch.nn.functional as F

class Head(nn.Module):
    def __init__(self, n_embd, head_size, block_size, dropout=0.0):
        """key, query and value projections, a registered tril buffer, and dropout on the attention weights."""
        super().__init__()
        self.head_size = head_size
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        """(B, T, n_embd) -> (B, T, head_size): scaled, causally masked attention."""
        T = x.shape[1]
        if T > self.tril.shape[0]:
            raise ValueError("Sequence length exceeds block_size")
        
        k = self.key(x)
        q = self.query(x)
        scores = (q @ k.transpose(-2, -1) * (self.head_size ** -0.5)).masked_fill(self.tril[:T,:T]==0, -torch.inf)
        weights = self.dropout(F.softmax(scores, dim=-1))
        return weights @ self.value(x)

# Step 9 - MultiHeadAttention (not yet solved)
# TODO: implement

# Step 10 - FeedForward (not yet solved)
# TODO: implement

# Step 11 - LayerNorm (not yet solved)
# TODO: implement

# Step 12 - Block (not yet solved)
# TODO: implement

# Step 13 - GPTLanguageModel (not yet solved)
# TODO: implement

