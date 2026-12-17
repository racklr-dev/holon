#!/usr/bin/env python3
"""Reference Transformer and Mamba-lite byte-LM baselines for the GLA runs.

External benchmark oracle only (not part of the Jolt library): trains small
PyTorch models with roughly the same parameter count, data split, sequence
length, optimizer and number of steps as `holon.bench.lm/run-gla`.

Run with:
  uv run --python 3.12 --with torch python bench/baselines_torch.py \
      data/tinystories_valid_200k.txt 800 0.01
"""
import math
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(1)


def read_bytes(path, limit=200000):
    with open(path, "rb") as f:
        return list(f.read(limit))


def val_sequences(tokens, val_start, seq_len=32, n=256):
    return [tokens[val_start + i * seq_len: val_start + (i + 1) * seq_len] for i in range(n)]


def evaluate(model, seqs):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_n = 0
    with torch.no_grad():
        for seq in seqs:
            x = torch.tensor(seq, dtype=torch.long).unsqueeze(0)  # (1,T)
            logits = model(x[:, :-1])  # (1,T-1,V)
            targets = x[:, 1:]
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="sum")
            total_loss += float(loss)
            total_correct += int((logits.argmax(-1) == targets).sum())
            total_n += targets.numel()
    return total_loss / total_n, total_correct / total_n


class TinyTransformer(nn.Module):
    def __init__(self, vocab=256, d_model=16, n_heads=2, mlp=32, max_len=32):
        super().__init__()
        self.tok = nn.Embedding(vocab, d_model)
        self.pos = nn.Embedding(max_len, d_model)
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.ln2 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, mlp)
        self.fc2 = nn.Linear(mlp, d_model)
        self.ln_f = nn.LayerNorm(d_model)
        self.n_heads = n_heads
        self.d_model = d_model

        # small init like the GLA model
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.uniform_(p, -0.2, 0.2)

    def forward(self, ids):
        B, T = ids.shape
        x = self.tok(ids) + self.pos(torch.arange(T, device=ids.device)).unsqueeze(0)
        h = self.ln1(x)
        qkv = self.qkv(h).view(B, T, 3, self.n_heads, self.d_model // self.n_heads)
        q, k, v = qkv.unbind(dim=2)  # (B,T,H,Dh)
        q, k, v = [t.transpose(1, 2) for t in (q, k, v)]  # (B,H,T,Dh)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_model // self.n_heads)
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=ids.device), diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))
        att = torch.softmax(scores, dim=-1) @ v
        att = att.transpose(1, 2).reshape(B, T, self.d_model)
        x = x + self.proj(att)
        x = x + self.fc2(F.relu(self.fc1(self.ln2(x))))
        x = self.ln_f(x)
        return x @ self.tok.weight.T


class MambaLite(nn.Module):
    def __init__(self, vocab=256, d_model=16, d_inner=32, d_state=8, d_conv=3, dt_rank=4):
        super().__init__()
        self.tok = nn.Embedding(vocab, d_model)
        self.d_model = d_model
        self.d_inner = d_inner
        self.d_state = d_state
        self.in_proj = nn.Linear(d_model, 2 * d_inner, bias=False)
        self.conv = nn.Conv1d(d_inner, d_inner, kernel_size=d_conv, groups=d_inner, bias=True)
        self.x_proj = nn.Linear(d_inner, dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(dt_rank, d_inner, bias=True)
        self.A_log = nn.Parameter(torch.log(torch.arange(1, d_state + 1, dtype=torch.float32)).repeat(d_inner, 1))
        self.D = nn.Parameter(torch.ones(d_inner))
        self.out_proj = nn.Linear(d_inner, d_model, bias=False)
        self.norm = nn.LayerNorm(d_model, eps=1e-5)
        self.d_conv = d_conv
        self.dt_rank = dt_rank
        for p in self.parameters():
            if p.dim() > 1 and p is not self.A_log:
                nn.init.uniform_(p, -0.2, 0.2)

    def forward(self, ids):
        B, T = ids.shape
        x = self.tok(ids)
        h = self.norm(x)
        xz = self.in_proj(h)
        x_in, z = xz.chunk(2, dim=-1)
        # causal depthwise conv along time
        xc = F.conv1d(F.pad(x_in.transpose(1, 2), (self.d_conv - 1, 0)), self.conv.weight, self.conv.bias, groups=self.d_inner)
        xc = xc.transpose(1, 2)
        xc = F.silu(xc)
        proj = self.x_proj(xc)
        dt, Bp, Cp = proj.split([self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = F.softplus(self.dt_proj(dt))  # (B,T,d_inner)
        A = -torch.exp(self.A_log)  # (d_inner,d_state)
        state = torch.zeros(B, self.d_inner, self.d_state, device=ids.device)
        ys = []
        for t in range(T):
            dA = torch.exp(dt[:, t, :].unsqueeze(-1) * A.unsqueeze(0))  # (B,di,ds)
            dB = dt[:, t, :].unsqueeze(-1) * Bp[:, t, :].unsqueeze(1)  # (B,di,ds)
            state = dA * state + dB * xc[:, t, :].unsqueeze(-1)
            y_t = (state * Cp[:, t, :].unsqueeze(1)).sum(-1)  # (B,di)
            ys.append(y_t)
        y = torch.stack(ys, dim=1) + self.D.unsqueeze(0).unsqueeze(0) * xc
        y = y * F.silu(z)
        out = x + self.out_proj(y)
        out = self.norm(out)
        return out @ self.tok.weight.T


def train_baseline(model, tokens, train_end, steps, lr, seq_len=32, seed=2, every=0):
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    for step in range(1, steps + 1):
        start = int(torch.randint(0, max(1, train_end - seq_len), (1,), generator=g).item())
        seq = torch.tensor(tokens[start:start + seq_len], dtype=torch.long).unsqueeze(0)
        logits = model(seq[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), seq[:, 1:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if every and step % every == 0:
            print(f"  step {step} train-nats {float(loss.detach()):.4f}")
    return model


def run(path, steps=800, lr=0.01, seed=1, every=0, mode="small", val_seqs=256):
    tokens = read_bytes(path, limit=1000000)
    n = len(tokens)
    if mode == "large":
        seq_len, d_model, n_heads, mlp, d_inner = 48, 24, 4, 48, 56
        train_end, val_start = min(800000, n - 200000), n - 100000
    else:
        seq_len, d_model, n_heads, mlp, d_inner = 32, 16, 2, 32, 32
        train_end, val_start = min(120000, n - 20000), n - 10000
    seqs = val_sequences(tokens, val_start, seq_len=seq_len, n=val_seqs)
    for name, ctor in (("transformer", lambda: TinyTransformer(d_model=d_model, n_heads=n_heads, mlp=mlp, max_len=seq_len)),
                       ("mamba-lite", lambda: MambaLite(d_model=d_model, d_inner=d_inner, d_state=8, d_conv=3, dt_rank=4))):
        torch.manual_seed(seed)
        model = ctor()
        params = sum(p.numel() for p in model.parameters())
        init_loss, init_acc = evaluate(model, seqs)
        model = train_baseline(model, tokens, train_end, steps, lr, seq_len=seq_len, seed=seed + 100, every=every)
        loss, acc = evaluate(model, seqs)
        print(f"{name:12s} mode={mode} seed={seed} steps={steps} params={params} init-nats={init_loss:.4f} val-nats={loss:.4f} bpb={loss / math.log(2):.4f} acc={acc:.4f}")


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "data/tinystories_valid_200k.txt"
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 800
    lr = float(sys.argv[3]) if len(sys.argv) > 3 else 0.01
    seeds = [int(x) for x in sys.argv[4].split(",")] if len(sys.argv) > 4 else [1]
    mode = sys.argv[5] if len(sys.argv) > 5 else "small"
    val_seqs = int(sys.argv[6]) if len(sys.argv) > 6 else 256
    for seed in seeds:
        print("==", path, "seed", seed, "mode", mode, "val_seqs", val_seqs)
        run(path, steps=steps, lr=lr, seed=seed, mode=mode, val_seqs=val_seqs)
