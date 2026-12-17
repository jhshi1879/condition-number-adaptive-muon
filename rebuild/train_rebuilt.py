import argparse
import json
import math
import os
import sys

with open(sys.argv[0]) as f:
    code = f.read() # read the code of this file ASAP, for logging
import atexit
import glob
import time
import uuid
from dataclasses import dataclass

import numpy as np
import torch
import torch._inductor.config as config
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP


def register_pod_shutdown():
    if os.environ.get("STOP_RUNPOD_ON_EXIT") == "1" and os.environ.get("RANK") == "0":
        def stop_runpod_on_exit():
            import runpod

            runpod.api_key = os.environ["RUNPOD_API_KEY"]
            pod_id = os.environ["RUNPOD_POD_ID"]
            print(f"Requesting stop for pod {pod_id}...", flush=True)
            runpod.stop_pod(pod_id)

        atexit.register(stop_runpod_on_exit)
register_pod_shutdown()

# -----------------------------------------------------------------------------
# Muon optimizer

def zeropower_via_svd(G, steps=None):
    U, S, V = G.svd()
    return U @ V.T

@torch.compile
def zeropower_via_newtonschulz5(G, steps=10, eps=1e-7):
    """
    Newton-Schulz iteration to compute the zeroth power / orthogonalization of G. We opt to use a
    quintic iteration whose coefficients are selected to maximize the slope at zero. For the purpose
    of minimizing steps, it turns out to be empirically effective to keep increasing the slope at
    zero even beyond the point where the iteration no longer converges all the way to one everywhere
    on the interval. This iteration therefore does not produce UV^T but rather something like US'V^T
    where S' is diagonal with S_{ii}' \sim Uniform(0.5, 1.5), which turns out not to hurt model
    performance at all relative to UV^T, where USV^T = G is the SVD.
    """
    assert len(G.shape) == 2
    a, b, c = (3.4445, -4.7750,  2.0315)
    X = G.bfloat16() / (G.norm() + eps) # ensure top singular value <= 1
    if G.size(0) > G.size(1):
        X = X.T
    for _ in range(steps):
        A = X @ X.T
        B = A @ X
        X = a * X + b * B + c * A @ B
    if G.size(0) > G.size(1):
        X = X.T
    return X.to(G.dtype)

zeropower_backends = dict(svd=zeropower_via_svd, newtonschulz5=zeropower_via_newtonschulz5)

# -----------------------------------------------------------------------------
# Rebuilt condition-number-adaptive Muon (December 2026)
#
# The update is Muon's update with the singular values of the Newton-Schulz output O
# re-weighted by (sigma / sigma_max)**(1 - alpha), where sigma are the singular values of the
# momentum block. alpha = 1 skips the re-weighting and is Muon, bit for bit. The re-weighted
# block is rescaled to O's Frobenius norm, so every alpha takes the same RMS step as Muon.

def chebyshev_power_coefficients(exponent, degree):
    """Chebyshev coefficients (float64, on CPU) of lam -> lam**exponent on [0, 1]."""
    nodes = torch.arange(degree + 1, dtype=torch.float64)
    theta = math.pi * (nodes + 0.5) / (degree + 1)
    samples = ((theta.cos() + 1) * 0.5).pow(exponent)
    coefficients = (2.0 / (degree + 1)) * (torch.cos(nodes[:, None] * theta[None, :]) @ samples)
    coefficients[0] *= 0.5
    return coefficients

def apply_chebyshev(gram, y, coefficients):
    """p(gram) @ y by Clenshaw's recurrence, for symmetric gram with spectrum in [0, 1].

    coefficients is a 1-D tensor on gram's device (T_k evaluated at 2 * gram - I)."""
    b1 = torch.zeros_like(y)
    b2 = torch.zeros_like(y)
    for k in range(coefficients.numel() - 1, 0, -1):
        b0 = 2 * (2 * (gram @ b1) - b1) - b2 + coefficients[k] * y
        b2, b1 = b1, b0
    return 2 * (gram @ b1) - b1 - b2 + coefficients[0] * y

def normalized_gram(g, eps=1e-7):
    """Gram matrix x x^T of the block in wide orientation, scaled so its spectrum lies in [0, 1].

    Scales by an upper bound on lambda_max: ||G^8||_F^(1/8) >= lambda_max(G)."""
    x = g.float()
    x = x / x.norm().clamp_min(eps)
    if x.size(0) > x.size(1):
        x = x.T
    gram = x @ x.T
    gram = gram / gram.norm().clamp_min(eps)
    # ||gram^8||_F = n1^4 n2^2 n3, with n_k the norms of the renormalized repeated squares.
    power, log_norm8 = gram, 0.0
    for k in range(3):
        power = power @ power
        n = power.norm().clamp_min(eps)
        log_norm8 = log_norm8 + (2 ** (2 - k)) * n.log()
        power = power / n
    bound = (log_norm8 / 8).exp()
    return gram / bound.clamp_min(eps)

def spectral_reweight(g, o, coefficients, eps=1e-7):
    """Re-weight Muon's output o by p(G) ~ (sigma/sigma_max)^(1-alpha); keep o's Frobenius norm."""
    gram = normalized_gram(g, eps)
    y = o.float()
    transposed = y.size(0) > y.size(1)
    if transposed:
        y = y.T
    result = apply_chebyshev(gram, y, coefficients)
    result = result * (y.norm() / result.norm().clamp_min(eps))
    if transposed:
        result = result.T
    return result.to(o.dtype)

def spectral_reweight_eigh(g, o, exponent, eps=1e-7):
    """Exact version of spectral_reweight: p(G) = V diag(lam^exponent) V^T from an eigensolve of G.

    The Chebyshev polynomial cannot follow lam^exponent below lam ~ 1e-3 (it flattens at p(0), so the
    weakest directions get several times their target gain). This path has no such floor beyond
    float64 round-off; it costs one batched-in-time eigh of the m x m Gram per block per step."""
    x = g.double()
    x = x / x.norm().clamp_min(eps)
    if x.size(0) > x.size(1):
        x = x.T
    lam, vecs = torch.linalg.eigh(x @ x.T)
    lam = (lam / lam[-1].clamp_min(eps)).clamp(0, 1)
    weights = lam.pow(exponent)
    reweight = ((vecs * weights) @ vecs.T).float()
    y = o.float()
    transposed = y.size(0) > y.size(1)
    if transposed:
        y = y.T
    result = reweight @ y
    result = result * (y.norm() / result.norm().clamp_min(eps))
    if transposed:
        result = result.T
    return result.to(o.dtype)

def alpha_from_kappa(kappa, kappa0):
    """The recorded rule: alpha = 0 below kappa0, else 1 - log(kappa0) / log(kappa)."""
    if not kappa > kappa0:
        return 0.0
    return min(1.0, max(0.0, 1.0 - math.log(kappa0) / math.log(kappa)))

def exact_kappa(g, upper_q=0.95, lower_q=0.05):
    """Robust condition number sigma_{upper_q} / sigma_{lower_q} from an exact eigensolve."""
    x = g.double()
    if x.size(0) > x.size(1):
        x = x.T
    lam = torch.linalg.eigvalsh(x @ x.T).clamp_min(0)
    sigma = lam.sqrt()
    lo = torch.quantile(sigma, lower_q)
    hi = torch.quantile(sigma, upper_q)
    return float(hi / lo.clamp_min(torch.finfo(torch.float64).tiny))

class RebuiltAdaptiveMuon(torch.optim.Optimizer):
    """Muon (train_gpt2.py) with per-block partial whitening.

    Momentum, Nesterov, the QKV split, the Newton-Schulz backend and the step scale are Muon's.
    Each block's NS output O is replaced by p(G) O / ||p(G) O||_F * ||O||_F, where
    p(lam) = lam^((1 - alpha) / 2) on the Gram matrix G of the block (normalized to spectrum [0, 1]),
    computed exactly by an eigensolve (transform='eigh', default) or by a degree-`degree` Chebyshev
    polynomial (transform='cheb', cheaper, but it over-boosts directions with lam below ~1e-3). The target spectrum is s_NS(sigma) * (sigma/sigma_max)^(1-alpha):
    Muon's own, damped on weak directions. alpha = 1 skips the polynomial (exactly Muon).

    alpha: a float in [0, 1] (fixed for every block) or 'adaptive'. Adaptive alpha follows the
    recorded rule alpha = 1 - log(kappa0)/log(kappa), with kappa = sigma95/sigma5 of the block's
    momentum from an exact eigensolve every kappa_every steps (the recorded moment estimator
    undershot and was capped at alpha <= 0.457).
    """
    def __init__(self, params, lr=3e-4, momentum=0.95, nesterov=True, backend_steps=5,
                 alpha='adaptive', kappa0=10.0, kappa_every=25, transform='eigh', degree=32, eps=1e-7):
        if alpha != 'adaptive' and not (isinstance(alpha, (int, float)) and 0 <= alpha <= 1):
            raise ValueError("alpha must be 'adaptive' or a number in [0, 1]")
        if transform not in ('eigh', 'cheb'):
            raise ValueError("transform must be 'eigh' or 'cheb'")
        if kappa0 <= 1 or kappa_every < 1 or degree < 1:
            raise ValueError("need kappa0 > 1, kappa_every >= 1 and degree >= 1")
        defaults = dict(lr=lr, momentum=momentum, nesterov=nesterov, backend_steps=backend_steps)
        super().__init__(params, defaults)
        self.alpha = alpha
        self.kappa0 = kappa0
        self.kappa_every = kappa_every
        self.degree = degree
        self.transform = transform
        self.eps = eps
        self.diag_rows = None  # set to a list to collect per-block (alpha, kappa) on refresh

    def _block_alpha(self, state, i, g1, param):
        """alpha for block i; in adaptive mode kappa is refreshed at steps 1, 1 + kappa_every, ..."""
        if self.alpha != 'adaptive':
            return float(self.alpha)
        alphas = state.setdefault('alphas', {})
        if (state['step'] - 1) % self.kappa_every == 0 or i not in alphas:
            kappa = exact_kappa(g1)
            alphas[i] = alpha_from_kappa(kappa, self.kappa0)
            if self.diag_rows is not None:
                self.diag_rows.append(dict(param=param, block=i, step=state['step'],
                                           alpha=alphas[i], kappa=kappa))
        return alphas[i]

    def _coefficients(self, alpha, device):
        cache = self.__dict__.setdefault('_coefficient_cache', {})
        key = (alpha, str(device))
        if key not in cache:
            cache[key] = chebyshev_power_coefficients((1 - alpha) / 2, self.degree).to(
                device=device, dtype=torch.float32)
        return cache[key]

    def _transform(self, state, i, g1, param, steps):
        o = zeropower_via_newtonschulz5(g1, steps=steps)
        alpha = self._block_alpha(state, i, g1, param)
        if alpha == 1.0:
            return o
        if self.transform == 'eigh':
            return spectral_reweight_eigh(g1, o, (1 - alpha) / 2, self.eps)
        return spectral_reweight(g1, o, self._coefficients(alpha, g1.device), self.eps)

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr = group['lr']
            momentum = group['momentum']
            steps = group['backend_steps']
            for p in group['params']:
                g = p.grad
                if g is None:
                    continue
                state = self.state[p]
                if 'momentum_buffer' not in state:
                    state['momentum_buffer'] = torch.zeros_like(g)
                state['step'] = state.get('step', 0) + 1
                buf = state['momentum_buffer']
                buf.mul_(momentum).add_(g)
                if group['nesterov']:
                    g = g.add(buf, alpha=momentum)
                if g.size(0) == 3 * g.size(1): # split grouped QKV parameters, as Muon does
                    g = torch.cat([self._transform(state, i, g1, p, steps)
                                   for i, g1 in enumerate(g.split(g.size(1)))])
                    scale = g.size(1)**0.5
                else:
                    g = self._transform(state, 0, g, p, steps)
                    scale = max(g.size(0), g.size(1))**0.5 # Muon's scale
                p.data.add_(g, alpha=-lr * scale)

class Muon(torch.optim.Optimizer):
    """
    Muon: MomentUm Orthogonalized by Newton-schulz

    Muon internally runs standard SGD-momentum, and then performs an orthogonalization post-
    processing step, in which each 2D parameter's update is replaced with the nearest orthogonal
    matrix. To efficiently orthogonalize each update, we use a Newton-Schulz iteration, which has
    the advantage that it can be stably run in bfloat16 on the GPU.

    Some warnings:
    - This optimizer assumes that all parameters passed in are 2D.
    - It should not be used for the embedding layer, the final fully connected layer, or any {0,1}-D
    parameters; those should all be optimized by a standard method (e.g., AdamW).
    - To use it with 4D convolutional filters, it works well to just flatten their last 3 dimensions.
    - We believe it is unlikely to work well for training with small batch size.
    - We believe it may not work well for finetuning pretrained models, but we haven't tested this.
    - We have not yet tried this optimizer for training scenarios larger than NanoGPT (124M).

    Arguments:
        lr: The learning rate used by the internal SGD.
        momentum: The momentum used by the internal SGD.
        nesterov: Whether to use Nesterov-style momentum in the internal SGD. (recommended)
        backend: The chosen backend for the orthogonalization step. (recommended: 'newtonschulz5')
        backend_steps: The number of iteration steps to use in the backend, if it is iterative.
    """
    def __init__(self, params, lr=3e-4, momentum=0.95, nesterov=True, backend='newtonschulz5', backend_steps=5):
        defaults = dict(lr=lr, momentum=momentum, nesterov=nesterov, backend=backend, backend_steps=backend_steps)
        super().__init__(params, defaults)

    def step(self):
        for group in self.param_groups:
            lr = group['lr']
            momentum = group['momentum']
            zeropower_backend = zeropower_backends[group['backend']]
            for p in group['params']:
                g = p.grad
                if g is None:
                    continue
                state = self.state[p]
                if 'momentum_buffer' not in state:
                    state['momentum_buffer'] = torch.zeros_like(g)
                buf = state['momentum_buffer']
                buf.mul_(momentum).add_(g)
                if group['nesterov']:
                    g = g.add(buf, alpha=momentum)
                if g.size(0) == 3 * g.size(1): # split grouped QKV parameters
                    g = torch.cat([zeropower_backend(g1, steps=group['backend_steps']) for g1 in g.split(g.size(1))])
                    scale = g.size(1)**0.5
                else:
                    g = zeropower_backend(g, steps=group['backend_steps'])
                    scale = max(g.size(0), g.size(1))**0.5 # scale to have update.square().mean() == 1
                p.data.add_(g, alpha=-lr * scale)

# -----------------------------------------------------------------------------
# PyTorch nn.Module definitions for the GPT-2 model

class Rotary(torch.nn.Module):

    def __init__(self, dim, base=10000):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)
        self.seq_len_cached = None
        self.cos_cached = None
        self.sin_cached = None

    def forward(self, x):
        seq_len = x.shape[1]
        if seq_len != self.seq_len_cached:
            self.seq_len_cached = seq_len
            t = torch.arange(seq_len, device=x.device).type_as(self.inv_freq)
            freqs = torch.outer(t, self.inv_freq).to(x.device)
            self.cos_cached = freqs.cos()
            self.sin_cached = freqs.sin()
        return self.cos_cached[None, :, None, :], self.sin_cached[None, :, None, :]

def apply_rotary_emb(x, cos, sin):
    assert x.ndim == 4 # multihead attention
    d = x.shape[3]//2
    x1 = x[..., :d]
    x2 = x[..., d:]
    y1 = x1 * cos + x2 * sin
    y2 = x1 * (-sin) + x2 * cos
    return torch.cat([y1, y2], 3)

def rmsnorm(x0, eps=1e-6):
    x = x0.float()
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return x.type_as(x0)

class CausalSelfAttention(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = self.n_embd // self.n_head
        assert self.n_embd % self.n_head == 0
        # key, query, value projections for all heads, but in a batch
        self.c_attn = nn.Linear(self.n_embd, 3 * self.n_embd, bias=False)
        # output projection
        self.c_proj = nn.Linear(self.n_embd, self.n_embd, bias=False)
        self.rotary = Rotary(self.head_dim)

    def forward(self, x):
        B, T, C = x.size() # batch size, sequence length, embedding dimensionality (n_embd)
        # calculate query, key, values for all heads in batch and move head forward to be the batch dim
        qkv = self.c_attn(x)
        q, k, v = qkv.split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, self.head_dim)
        q = q.view(B, T, self.n_head, self.head_dim)
        v = v.view(B, T, self.n_head, self.head_dim)
        cos, sin = self.rotary(q)
        q = apply_rotary_emb(q, cos, sin)
        k = apply_rotary_emb(k, cos, sin)
        y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C) # re-assemble all head outputs side by side
        # output projection
        y = self.c_proj(y)
        return y

class MLP(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.c_fc    = nn.Linear(config.n_embd, 4 * config.n_embd, bias=False)
        self.c_proj  = nn.Linear(4 * config.n_embd, config.n_embd, bias=False)

    def forward(self, x):
        x = self.c_fc(x)
        x = F.gelu(x)
        x = self.c_proj(x)
        return x

class Block(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.attn = CausalSelfAttention(config)
        self.mlp = MLP(config)
        self.attn_scale = (1 / (2 * config.n_layer)**0.5)

    def forward(self, x):
        x = x + self.attn_scale * self.attn(rmsnorm(x))
        x = x + self.mlp(rmsnorm(x))
        return x

# -----------------------------------------------------------------------------
# The main GPT-2 model

@dataclass
class GPTConfig:
    vocab_size : int = 50257
    n_layer : int = 12
    n_head : int = 12
    n_embd : int = 768

class GPT(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.config = config

        self.transformer = nn.ModuleDict(dict(
            wte = nn.Embedding(config.vocab_size, config.n_embd),
            h = nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
        ))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.transformer.wte.weight = self.lm_head.weight # https://paperswithcode.com/method/weight-tying

    def forward(self, idx, targets=None, return_logits=True):
        b, t = idx.size()
        pos = torch.arange(0, t, dtype=torch.long, device=idx.device) # shape (t)

        # forward the GPT model itself
        x = self.transformer.wte(idx) # token embeddings of shape (b, t, n_embd)

        for block in self.transformer.h:
            x = block(x)
        x = rmsnorm(x)

        if targets is not None:
            # if we are given some desired targets also calculate the loss
            logits = self.lm_head(x)
            logits = logits.float() # use tf32/fp32 for logits
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)
        else:
            # inference-time mini-optimization: only forward the lm_head on the very last position
            logits = self.lm_head(x[:, [-1], :]) # note: using list [-1] to preserve the time dim
            logits = logits.float() # use tf32/fp32 for logits
            loss = None

        # there are performance reasons why not returning logits is prudent, if not needed
        if not return_logits:
            logits = None

        return logits, loss

# -----------------------------------------------------------------------------
# Our own simple Distributed Data Loader

def _peek_data_shard(filename):
    # only reads the header, returns header data
    with open(filename, "rb") as f:
        # first read the header, which is 256 int32 integers (4 bytes each)
        header = np.frombuffer(f.read(256*4), dtype=np.int32)
    if header[0] != 20240520:
        print("ERROR: magic number mismatch in the data .bin file!")
        print("---> HINT: Are you passing in a correct file with --input_bin?")
        print("---> HINT: Dataset encoding changed recently, re-run data prepro or refer again to README")
        print("---> HINT: For example re-run: `python dev/data/tinyshakespeare.py`, then re-try")
        exit(1)
    assert header[1] == 1, "unsupported version"
    ntok = header[2] # number of tokens (claimed)
    return ntok # for now just return the number of tokens

def _load_data_shard(filename):
    with open(filename, "rb") as f:
        # first read the header, which is 256 int32 integers (4 bytes each)
        header = np.frombuffer(f.read(256*4), dtype=np.int32)
        assert header[0] == 20240520, "magic number mismatch in the data .bin file"
        assert header[1] == 1, "unsupported version"
        ntok = header[2] # number of tokens (claimed)
        # the rest of it are tokens, stored as uint16
        tokens = np.frombuffer(f.read(), dtype=np.uint16)
    assert len(tokens) == ntok, "number of tokens read does not match header?"
    return tokens

class DistributedDataLoader:
    def __init__(self, filename_pattern, B, T, process_rank, num_processes):
        self.process_rank = process_rank
        self.num_processes = num_processes
        self.B = B
        self.T = T

        # glob files that match the pattern
        self.files = sorted(glob.glob(filename_pattern))
        assert len(self.files) > 0, f"did not find any files that match the pattern {filename_pattern}"

        # load and validate all data shards, count number of tokens in total
        ntok_total = 0
        for fname in self.files:
            shard_ntok = _peek_data_shard(fname)
            assert shard_ntok >= num_processes * B * T + 1
            ntok_total += int(shard_ntok)
        self.ntok_total = ntok_total

        # kick things off
        self.reset()

    def reset(self):
        self.current_shard = 0
        self.current_position = self.process_rank * self.B * self.T
        self.tokens = _load_data_shard(self.files[self.current_shard])

    def advance(self): # advance to next data shard
        self.current_shard = (self.current_shard + 1) % len(self.files)
        self.current_position = self.process_rank * self.B * self.T
        self.tokens = _load_data_shard(self.files[self.current_shard])

    def next_batch(self):
        B = self.B
        T = self.T
        buf = self.tokens[self.current_position : self.current_position+B*T+1]
        buf = torch.tensor(buf.astype(np.int32), dtype=torch.long)
        x = (buf[:-1]).view(B, T) # inputs
        y = (buf[1:]).view(B, T) # targets
        # advance current position and load next shard if necessary
        self.current_position += B * T * self.num_processes
        if self.current_position + (B * T * self.num_processes + 1) > len(self.tokens):
            self.advance()
        return x.cuda(), y.cuda()

# -----------------------------------------------------------------------------
# int main

@dataclass
class Hyperparameters:
    # data hyperparams
    input_bin : str = 'data/fineweb10B/fineweb_train_*.bin' # input .bin to train on
    input_val_bin : str = 'data/fineweb10B/fineweb_val_*.bin' # input .bin to eval validation loss on
    # optimization hyperparams
    batch_size : int = 8*64 # batch size, in sequences, across all devices
    device_batch_size : int = 64 # batch size, in sequences, per device
    sequence_length : int = 1024 # sequence length, in tokens
    num_iterations : int = 6200 # number of iterations to run
    learning_rate : float = 0.0036
    warmup_iters : int = 0
    warmdown_iters : int = 1800 # number of iterations of linear warmup/warmdown for triangular or trapezoidal schedule
    weight_decay : float = 0
    # evaluation and logging hyperparams
    val_loss_every : int = 125 # every how many steps to evaluate val loss? 0 for only at the end
    val_tokens : int = 10485760 # how many tokens of validation data? it's important to keep this fixed for consistent comparisons
    save_every : int = 1000 # every how many steps to save the checkpoint? 0 for only at the end
defaults = Hyperparameters()
parser = argparse.ArgumentParser(description="Train GPT-2 with Muon or the rebuilt adaptive Muon.")
parser.add_argument("--device-batch-size", type=int, default=defaults.device_batch_size)
parser.add_argument("--num-iterations", type=int, default=defaults.num_iterations)
parser.add_argument("--warmdown-iters", type=int, default=defaults.warmdown_iters)
parser.add_argument("--val-loss-every", type=int, default=defaults.val_loss_every)
parser.add_argument("--val-tokens", type=int, default=defaults.val_tokens)
parser.add_argument("--optimizer", choices=("muon", "rebuilt"), default="rebuilt",
                    help="muon: train_gpt2.py's Muon class, unchanged; rebuilt: RebuiltAdaptiveMuon")
parser.add_argument("--alpha", type=str, default="adaptive",
                    help="'adaptive' or a fixed alpha in [0, 1] (1 is Muon) for --optimizer rebuilt")
parser.add_argument("--kappa0", type=float, default=10.0)
parser.add_argument("--kappa-every", type=int, default=25)
parser.add_argument("--transform", choices=("eigh", "cheb"), default="eigh",
                    help="eigh: exact reweight by eigensolve; cheb: Chebyshev polynomial of --degree")
parser.add_argument("--degree", type=int, default=32)
parser.add_argument("--matrix-lr-mult", type=float, default=1.0,
                    help="multiplies the matrix (Muon) learning rate 0.1 * 0.0036 only")
parser.add_argument("--seed", type=int, default=0, help="torch seed for the model initialization")
parser.add_argument("--save-checkpoint", action="store_true", help="save the final state (off by default)")
parser.add_argument("--run-name", type=str, default=None)
options = parser.parse_args()
if options.device_batch_size <= 0 or options.num_iterations <= 0:
    parser.error("device batch size and number of iterations must be positive")
if not 0 < options.warmdown_iters <= options.num_iterations:
    parser.error("warmdown iterations must be positive and no greater than number of iterations")
if options.val_loss_every < 0 or options.val_tokens <= 0:
    parser.error("validation interval must be nonnegative and validation tokens positive")
if options.alpha != "adaptive":
    try:
        options.alpha = float(options.alpha)
    except ValueError:
        parser.error("--alpha must be 'adaptive' or a number")
    if not 0 <= options.alpha <= 1:
        parser.error("--alpha must lie in [0, 1]")
if not 0 <= options.seed < 2**32:
    parser.error("--seed must lie in [0, 2**32)")
if options.matrix_lr_mult <= 0 or not math.isfinite(options.kappa0) or options.kappa_every < 1 or options.degree < 1 or options.kappa0 <= 1:
    parser.error("need matrix-lr-mult > 0, kappa-every >= 1, degree >= 1 and kappa0 > 1")
if options.optimizer == "muon" and any(getattr(options, k) != parser.get_default(k)
                                        for k in ("alpha", "kappa0", "kappa_every", "transform", "degree")):
    parser.error("--alpha, --kappa0, --kappa-every, --transform and --degree apply only to --optimizer rebuilt")
args = Hyperparameters(
    device_batch_size=options.device_batch_size,
    num_iterations=options.num_iterations,
    warmdown_iters=options.warmdown_iters,
    val_loss_every=options.val_loss_every,
    val_tokens=options.val_tokens,
)

# set up DDP (distributed data parallel). torchrun sets this env variable
assert torch.cuda.is_available()
dist.init_process_group(backend='nccl')
ddp_rank = int(os.environ['RANK'])
ddp_local_rank = int(os.environ['LOCAL_RANK'])
ddp_world_size = int(os.environ['WORLD_SIZE'])
device = f'cuda:{ddp_local_rank}'
torch.cuda.set_device(device)
print(f"using device: {device}")
master_process = (ddp_rank == 0) # this process will do logging, checkpointing etc.

# convenience variables
B, T = args.device_batch_size, args.sequence_length
# calculate the number of steps to take in the val loop.
assert args.val_tokens % (B * T * ddp_world_size) == 0
val_steps = args.val_tokens // (B * T * ddp_world_size)
# calculate the steps of gradient accumulation required to attain the desired global batch size.
assert args.batch_size % (B * ddp_world_size) == 0
train_accumulation_steps = args.batch_size // (B * ddp_world_size)

# load tokens
train_loader = DistributedDataLoader(args.input_bin, B, T, ddp_rank, ddp_world_size)
val_loader = DistributedDataLoader(args.input_val_bin, B, T, ddp_rank, ddp_world_size)
if master_process:
    print(f"Training DataLoader: total number of tokens: {train_loader.ntok_total} across {len(train_loader.files)} files")
    print(f"Validation DataLoader: total number of tokens: {val_loader.ntok_total} across {len(val_loader.files)} files")
x, y = train_loader.next_batch()

# init the model from scratch
num_vocab = 50257
torch.manual_seed(options.seed)
model = GPT(GPTConfig(vocab_size=num_vocab, n_layer=12, n_head=12, n_embd=768))
model = model.cuda()
if hasattr(config, "coordinate_descent_tuning"):
    config.coordinate_descent_tuning = True # suggested by @Chillee
model = torch.compile(model)
# here we wrap model into DDP container
model = DDP(model, device_ids=[ddp_local_rank])
raw_model = model.module # always contains the "raw" unwrapped model
ctx = torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16)

# init the optimizer(s)
optimizer1 = torch.optim.AdamW(raw_model.lm_head.parameters(), lr=args.learning_rate, betas=(0.9, 0.95),
                               weight_decay=args.weight_decay, fused=True)
matrix_lr = 0.1 * args.learning_rate * options.matrix_lr_mult
if options.optimizer == "muon":
    optimizer2 = Muon(raw_model.transformer.h.parameters(), lr=matrix_lr, momentum=0.95)
else:
    optimizer2 = RebuiltAdaptiveMuon(raw_model.transformer.h.parameters(), lr=matrix_lr, momentum=0.95,
                                     alpha=options.alpha, kappa0=options.kappa0,
                                     kappa_every=options.kappa_every, transform=options.transform,
                                     degree=options.degree)
    if master_process:
        optimizer2.diag_rows = []  # only rank 0 collects (and clears) the alpha/kappa log
param_names = {p: n for n, p in raw_model.transformer.h.named_parameters()}
optimizers = [optimizer1, optimizer2]
# learning rate decay scheduler (linear warmup and warmdown)
def get_lr(it):
    assert it <= args.num_iterations
    # 1) linear warmup for warmup_iters steps
    if it < args.warmup_iters:
        return (it+1) / args.warmup_iters
    # 2) constant lr for a while
    elif it < args.num_iterations - args.warmdown_iters:
        return 1.0
    # 3) linear warmdown
    else:
        decay_ratio = (args.num_iterations - it) / args.warmdown_iters
        return decay_ratio
schedulers = [torch.optim.lr_scheduler.LambdaLR(opt, get_lr) for opt in optimizers]

# begin logging
if master_process:
    run_id = options.run_name or str(uuid.uuid4())
    logdir = 'logs/%s/' % run_id
    os.makedirs(logdir, exist_ok=True)
    logfile = 'logs/%s.txt' % run_id
    # create the log file
    with open(logfile, "w") as f:
        # begin the log by printing this file (the Python code)
        f.write('='*100 + '\n')
        f.write(code)
        f.write('='*100 + '\n')
        # log information about the hardware/software environment this is running on
        # and print the full `nvidia-smi` to file
        f.write(f"Running pytorch {torch.version.__version__} compiled for CUDA {torch.version.cuda}\nnvidia-smi:\n")
        import subprocess
        result = subprocess.run(['nvidia-smi'], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        f.write(f'{result.stdout}\n')
        f.write('='*100 + '\n')
        f.write(f"options: {json.dumps(vars(options), allow_nan=False)}\n")
    diag_path = 'logs/%s/alpha_kappa.jsonl' % run_id

training_time_ms = 0
# start the clock
torch.cuda.synchronize()
t0 = time.time()
# begin training
train_loader.reset()
for step in range(args.num_iterations + 1):
    last_step = (step == args.num_iterations)
    # This effectively ignores timing first 10 steps, which are slower for weird reasons.
    # Alternately, and slightly more correctly in terms of benchmarking, we could do 10
    # steps with dummy data first, and then re-initialize the model and reset the loader.
    if step == 10:
        training_time_ms = 0
        t0 = time.time()
    timed_steps = float('nan') if step <= 11 else (step - 10) + 1 # <= 11 to avoid bug in val

    # once in a while evaluate the validation dataset
    if (last_step or (args.val_loss_every > 0 and step % args.val_loss_every == 0)):
        # stop the clock
        torch.cuda.synchronize()
        training_time_ms += 1000 * (time.time() - t0)
        # run validation batches
        model.eval()
        val_loader.reset()
        val_loss = 0.0
        for _ in range(val_steps):
            x_val, y_val = val_loader.next_batch()
            with torch.no_grad(): # of course, we'd like to use ctx here too, but that creates a torch.compile error for some reason
                _, loss = model(x_val, y_val, return_logits=False)
                val_loss += loss
        dist.all_reduce(val_loss, op=dist.ReduceOp.AVG)
        val_loss /= val_steps
        # log val loss to console and to logfile
        if master_process:
            print(f'step:{step}/{args.num_iterations} val_loss:{val_loss:.4f} train_time:{training_time_ms:.0f}ms step_avg:{training_time_ms/(timed_steps-1):.2f}ms')
            with open(logfile, "a") as f:
                f.write(f'step:{step}/{args.num_iterations} val_loss:{val_loss:.4f} train_time:{training_time_ms:.0f}ms step_avg:{training_time_ms/(timed_steps-1):.2f}ms\n')
        # start the clock again
        torch.cuda.synchronize()
        t0 = time.time()

    if master_process and options.save_checkpoint and (last_step or (args.save_every > 0 and step % args.save_every == 0)):
        # stop the clock
        torch.cuda.synchronize()
        training_time_ms += 1000 * (time.time() - t0)
        # save the state of the training process
        log = dict(step=step, code=code, model=raw_model.state_dict(), optimizers=[opt.state_dict() for opt in optimizers])
        torch.save(log, 'logs/%s/state_step%06d.pt' % (run_id, step))
        # start the clock again
        torch.cuda.synchronize()
        t0 = time.time()

    # bit confusing: we want to make sure to eval on 0th iteration
    # but also after the very last iteration. so we loop for step <= num_iterations
    # instead of just < num_iterations (one extra due to <=), only to do
    # the validation/sampling one last time, and then we break right here as we're done.
    if last_step:
        break

    # --------------- TRAINING SECTION BEGIN -----------------
    model.train()
    for i in range(1, train_accumulation_steps+1):
        # forward pass
        with ctx:
            _, loss = model(x, y, return_logits=False)
            train_loss = loss.detach()
        # advance the dataset for the next batch
        x, y = train_loader.next_batch()
        # backward pass
        if i < train_accumulation_steps:
            with model.no_sync(): # there's no need to sync gradients every accumulation step
                loss.backward()
        else:
            loss.backward() # just sync on the last step
    for p in model.parameters():
        p.grad /= train_accumulation_steps
    # step the optimizers and schedulers
    for opt, sched in zip(optimizers, schedulers):
        opt.step()
        sched.step()
    if master_process and getattr(optimizer2, 'diag_rows', None):
        with open(diag_path, "a") as f:  # alpha and kappa of each block, when refreshed
            for row in optimizer2.diag_rows:
                kappa = row['kappa'] if math.isfinite(row['kappa']) else None
                f.write(json.dumps(dict(step=row['step'], block=f"{param_names[row['param']]}[{row['block']}]",
                                        alpha=row['alpha'], kappa=kappa), allow_nan=False) + "\n")
        optimizer2.diag_rows.clear()
    # null the gradients
    model.zero_grad(set_to_none=True)
    # --------------- TRAINING SECTION END -------------------
    # everything that follows now is just diagnostics, prints, logging, etc.

    #dist.all_reduce(train_loss, op=dist.ReduceOp.AVG) # all-reducing the training loss would be more correct in terms of logging, but slower
    if master_process:
        approx_time = training_time_ms + 1000 * (time.time() - t0)
        print(f"step:{step+1}/{args.num_iterations} train_loss:{train_loss.item():.4f} train_time:{approx_time:.0f}ms step_avg:{approx_time/timed_steps:.2f}ms")
        with open(logfile, "a") as f:
            f.write(f"step:{step+1}/{args.num_iterations} train_loss:{train_loss.item():.4f} train_time:{approx_time:.0f}ms step_avg:{approx_time/timed_steps:.2f}ms\n")

if master_process:
    print(f"peak memory consumption: {torch.cuda.max_memory_allocated() // 1024 // 1024} MiB")

# -------------------------------------------------------------------------
# clean up nice
dist.destroy_process_group()
