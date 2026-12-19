"""
model.py - a small GPT-style (decoder-only) Transformer in plain PyTorch.
Every weight starts RANDOM. Nothing pretrained is used anywhere.

Data flow (read top to bottom):
   token IDs
     -> token embedding + position embedding
     -> N x [ LayerNorm -> masked self-attention -> add ]
             [ LayerNorm -> feed-forward         -> add ]
     -> final LayerNorm
     -> output layer (one score per vocabulary symbol)
     -> "which character comes next?"
"""
import json
import math
import os
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
from torch.nn import functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 100
    block_size: int = 256     # longest text (in tokens) the model can look at
    n_layer: int = 4          # number of Transformer blocks
    n_head: int = 4           # attention heads per block
    n_embd: int = 128         # size of the vector that represents each token
    dropout: float = 0.1      # randomly switch off units while training (anti-overfitting)


class CausalSelfAttention(nn.Module):
    """
    SELF-ATTENTION in simple words: every token looks at the earlier tokens and
    decides which ones matter for predicting the next character.
      Query (q): "what am I looking for?"
      Key   (k): "what do I contain?"
      Value (v): "what information do I hand over if you pick me?"
    MASKED (causal): a token may NOT look at later tokens - that would be
    cheating, because the later tokens are exactly what we want to predict.
    MULTI-HEAD: several attentions run side by side, each can learn a different
    pattern (e.g. one finds the project name, another finds the question word).
    """

    def __init__(self, cfg):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd)   # makes q, k, v together
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd)
        self.attn_drop = nn.Dropout(cfg.dropout)
        self.resid_drop = nn.Dropout(cfg.dropout)
        # lower-triangular matrix of 1s: position i may see positions <= i
        mask = torch.tril(torch.ones(cfg.block_size, cfg.block_size))
        self.register_buffer("mask", mask.view(1, 1, cfg.block_size, cfg.block_size))

    def forward(self, x):
        B, T, C = x.shape                        # batch, time (tokens), channels
        q, k, v = self.qkv(x).split(C, dim=2)
        hs = C // self.n_head                    # size per head
        q = q.view(B, T, self.n_head, hs).transpose(1, 2)   # (B, heads, T, hs)
        k = k.view(B, T, self.n_head, hs).transpose(1, 2)
        v = v.view(B, T, self.n_head, hs).transpose(1, 2)

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(hs)          # how well q matches k
        scores = scores.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))  # hide future
        weights = F.softmax(scores, dim=-1)                          # turn scores into percentages
        weights = self.attn_drop(weights)
        out = weights @ v                                            # weighted mix of values
        out = out.transpose(1, 2).contiguous().view(B, T, C)         # glue heads back together
        return self.resid_drop(self.proj(out))


class FeedForward(nn.Module):
    """A small 2-layer neural network applied to each token separately.
    It lets the model 'think' about what attention gathered."""

    def __init__(self, cfg):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cfg.n_embd, 4 * cfg.n_embd),
            nn.GELU(),
            nn.Linear(4 * cfg.n_embd, cfg.n_embd),
            nn.Dropout(cfg.dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    """One Transformer block = attention + feed-forward, each with a
    'residual connection' (x + something) so information and gradients flow easily."""

    def __init__(self, cfg):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.n_embd)   # LayerNorm keeps numbers in a stable range
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.n_embd)
        self.ff = FeedForward(cfg)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.ff(self.ln2(x))
        return x


class GPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        # Token embedding: a learnable vector for each symbol ("what is this character?")
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        # Position embedding: a learnable vector for each position ("where is it?")
        # Attention alone ignores order, so we must tell the model about positions.
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        # Output layer: turns each vector into one score per vocabulary symbol
        self.head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.apply(self._init_weights)   # RANDOM initialisation (no pretrained weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def num_params(self):
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx, targets=None):
        B, T = idx.shape
        assert T <= self.cfg.block_size, "sequence longer than block_size"
        pos = torch.arange(T, device=idx.device)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))
        for block in self.blocks:
            x = block(x)
        logits = self.head(self.ln_f(x))          # (B, T, vocab_size)
        loss = None
        if targets is not None:
            # Next-token prediction + cross-entropy. Targets equal to -100 are ignored
            # (we use that for padding and for the question part of each example).
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)),
                                   targets.view(-1), ignore_index=-100)
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, eos_id=None, temperature=0.0,
                 return_logprobs=False):
        """Write text one token at a time (batch size 1).
        temperature=0 -> always pick the most likely next token (deterministic).
        return_logprobs=True also returns how sure the model was about each token
        (used to detect questions it does not really know)."""
        logprobs = []
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.cfg.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]
            if temperature <= 0:
                nxt = torch.argmax(logits, dim=-1, keepdim=True)
            else:
                probs = F.softmax(logits / temperature, dim=-1)
                nxt = torch.multinomial(probs, num_samples=1)
            logprobs.append(F.log_softmax(logits, dim=-1)[0, nxt.item()].item())
            idx = torch.cat([idx, nxt], dim=1)
            if eos_id is not None and nxt.item() == eos_id:
                break
        return (idx, logprobs) if return_logprobs else idx


def load_trained_model(folder, device="cpu"):
    """Rebuild the model from config.json and load model_weights.pth. Works offline."""
    with open(os.path.join(folder, "config.json"), "r", encoding="utf-8") as f:
        saved = json.load(f)
    cfg = GPTConfig(**saved["model"])
    model = GPT(cfg)
    # minimum confidence below which the model says "I don't know" (set by train.py)
    model.confidence_threshold = saved.get("inference", {}).get("confidence_threshold", 0.0)
    state = torch.load(os.path.join(folder, "model_weights.pth"),
                       map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.to(device).eval()
    return model


def config_to_dict(cfg):
    return asdict(cfg)
