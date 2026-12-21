"""Train the 6-layer sweep GPT with vanilla Muon or Muon + linear spectral interpolation.

One trial per invocation (run under torchrun). The model, data, batch size,
validation set and schedule match the paired spectral confirmation; only the
matrix optimizer differs: it now uses Muon's sqrt(max(rows, cols)) update
scale and Newton-Schulz instead of exact SVD. See pilot/README.md.
"""
import argparse
import json
import math
import os
import sys
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

with open(sys.argv[0]) as f:
    code = f.read()
import glob

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "alpha_sweep"))
sys.path.insert(0, str(HERE))
from models import GPT, GPTConfig  # noqa: E402
import spectral_muon  # noqa: E402
from spectral_muon import SpectralMuon  # noqa: E402

for extra in (HERE.parent / "alpha_sweep" / "models.py", HERE / "spectral_muon.py"):
    code += f"\n# {extra.name}\n" + extra.read_text()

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

    def reset(self, start_shard=0):
        if not 0 <= start_shard < len(self.files):
            raise ValueError(f"start shard {start_shard} outside the {len(self.files)} shards found")
        self.current_shard = start_shard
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

def write_json(path, payload):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


@dataclass
class Hyperparameters:
    input_bin : str = str(HERE.parent / 'data' / 'fineweb10B' / 'fineweb_train_*.bin')
    input_val_bin : str = str(HERE.parent / 'data' / 'fineweb10B' / 'fineweb_val_*.bin')
    batch_size : int = 8*64 # sequences per step across all devices
    device_batch_size : int = 8
    sequence_length : int = 1024
    num_iterations : int = 500
    learning_rate : float = 0.0036 # AdamW (lm_head / tied embedding)
    matrix_lr : float = 0.00036 # Muon lr; train_gpt2.py uses 0.1 * learning_rate
    warmup_iters : int = 0
    warmdown_iters : int = 10
    weight_decay : float = 0
    val_loss_every : int = 25
    val_tokens : int = 1048576


def build_parser():
    defaults = Hyperparameters()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--alpha", type=spectral_muon.parse_alpha, default=1.0,
                        help="linear interpolation weight on NewtonSchulz(M), or 'adaptive' for the "
                             "condition-number-adaptive power transform; 1 is Muon "
                             "(renormalized to RMS 1; exact under --backend svd)")
    parser.add_argument("--kappa0", type=float, default=10.0,
                        help="target condition number for --alpha adaptive")
    parser.add_argument("--matrix-lr", type=float, default=defaults.matrix_lr)
    parser.add_argument("--backend", choices=sorted(spectral_muon.zeropower_backends), default="newtonschulz5")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--num-iterations", type=int, default=defaults.num_iterations)
    parser.add_argument("--warmdown-iters", type=int, default=defaults.warmdown_iters)
    parser.add_argument("--device-batch-size", type=int, default=defaults.device_batch_size)
    parser.add_argument("--val-loss-every", type=int, default=defaults.val_loss_every)
    parser.add_argument("--val-tokens", type=int, default=defaults.val_tokens)
    parser.add_argument("--scale", choices=spectral_muon.SCALES, default="rms",
                        help="rms: renormalize every block to RMS 1 (pilot); muon: raw NS output, "
                             "exactly train_gpt2.py's Muon (alpha=1 only)")
    parser.add_argument("--warmup-iters", type=int, default=defaults.warmup_iters)
    parser.add_argument("--switch-step", type=int,
                        help="from this step on, use --late-alpha/--late-scale (momentum kept)")
    parser.add_argument("--late-alpha", type=float)
    parser.add_argument("--late-scale", choices=spectral_muon.SCALES, default="rms")
    parser.add_argument("--init-checkpoint", type=Path,
                        help="start from these model weights (fresh optimizer state)")
    parser.add_argument("--save-checkpoint", type=Path, help="save the final model weights here")
    parser.add_argument("--train-start-shard", type=int, default=0,
                        help="first training shard to read (fine-tuning on unseen data)")
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    parser.add_argument("--result-file", type=Path)
    return parser


def validate(parser, options):
    if options.kappa0 <= 1:
        parser.error("kappa0 must be greater than 1")
    if not (math.isfinite(options.matrix_lr) and options.matrix_lr > 0):
        parser.error("matrix lr must be positive")
    if options.num_iterations <= 0 or options.device_batch_size <= 0:
        parser.error("iterations and device batch size must be positive")
    if not 0 < options.warmdown_iters <= options.num_iterations:
        parser.error("warmdown iterations must be in (0, num_iterations]")
    if not 0 <= options.warmup_iters <= options.num_iterations - options.warmdown_iters:
        parser.error("warmup iterations must fit before the warmdown")
    if options.train_start_shard < 0:
        parser.error("train start shard must be nonnegative")
    try:
        spectral_muon.check_alpha_and_scale(options.alpha, options.scale)
        if options.late_alpha is not None:
            spectral_muon.check_alpha_and_scale(options.late_alpha, options.late_scale)
    except ValueError as error:
        parser.error(str(error))
    if (options.switch_step is None) != (options.late_alpha is None):
        parser.error("--switch-step and --late-alpha go together")
    if options.late_alpha is None and options.late_scale != "rms":
        parser.error("--late-scale needs --switch-step and --late-alpha")
    if options.switch_step is not None and not 0 < options.switch_step < options.num_iterations:
        parser.error("switch step must be in (0, num_iterations)")
    if not 0 <= options.seed < 2**32:
        parser.error("seed must be in [0, 2**32)")


def main():
    parser = build_parser()
    options = parser.parse_args()
    validate(parser, options)
    args = Hyperparameters(
        device_batch_size=options.device_batch_size, num_iterations=options.num_iterations,
        matrix_lr=options.matrix_lr, warmdown_iters=options.warmdown_iters,
        warmup_iters=options.warmup_iters,
        val_loss_every=options.val_loss_every, val_tokens=options.val_tokens,
    )
    started = time.monotonic()
    np.random.seed(options.seed)
    torch.manual_seed(options.seed)
    torch.cuda.manual_seed_all(options.seed)

    assert torch.cuda.is_available()
    dist.init_process_group(backend='nccl')
    ddp_rank = int(os.environ['RANK'])
    ddp_local_rank = int(os.environ['LOCAL_RANK'])
    ddp_world_size = int(os.environ['WORLD_SIZE'])
    device = f'cuda:{ddp_local_rank}'
    torch.cuda.set_device(device)
    master_process = ddp_rank == 0

    B, T = args.device_batch_size, args.sequence_length
    assert args.val_tokens % (B * T * ddp_world_size) == 0
    val_steps = args.val_tokens // (B * T * ddp_world_size)
    assert args.batch_size % (B * ddp_world_size) == 0
    train_accumulation_steps = args.batch_size // (B * ddp_world_size)

    train_loader = DistributedDataLoader(args.input_bin, B, T, ddp_rank, ddp_world_size)
    val_loader = DistributedDataLoader(args.input_val_bin, B, T, ddp_rank, ddp_world_size)
    # As in the pilot, the first batch is fetched here and fetched again after the
    # reset below, so step 0 and step 1 both train on it (kept for reproducibility).
    train_loader.reset(options.train_start_shard)
    x, y = train_loader.next_batch()

    model = GPT(GPTConfig(vocab_size=50257)).cuda()
    if options.init_checkpoint is not None:
        model.load_state_dict(torch.load(options.init_checkpoint, map_location=device))
    base_model = model  # uncompiled, so saved state_dict keys have no _orig_mod. prefix
    model = torch.compile(model)
    model = DDP(model, device_ids=[ddp_local_rank])
    raw_model = model.module
    ctx = torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16)

    spectral_muon.zeropower_backends["newtonschulz5"] = torch.compile(
        spectral_muon.zeropower_via_newtonschulz5
    )
    optimizer1 = torch.optim.AdamW(raw_model.lm_head.parameters(), lr=args.learning_rate,
                                   betas=(0.9, 0.95), weight_decay=args.weight_decay, fused=True)
    optimizer2 = SpectralMuon(raw_model.transformer.h.parameters(), lr=args.matrix_lr,
                              momentum=0.95, alpha=options.alpha, backend=options.backend,
                              scale=options.scale, kappa0=options.kappa0)
    optimizers = [optimizer1, optimizer2]
    transform = dict(alpha=options.alpha, scale=options.scale, switch_step=options.switch_step,
                     late_alpha=options.late_alpha, late_scale=options.late_scale,
                     init_checkpoint=str(options.init_checkpoint) if options.init_checkpoint else None,
                     train_start_shard=options.train_start_shard)

    def get_lr(it):
        if it < args.warmup_iters:
            return (it + 1) / args.warmup_iters
        if it < args.num_iterations - args.warmdown_iters:
            return 1.0
        return (args.num_iterations - it) / args.warmdown_iters
    schedulers = [torch.optim.lr_scheduler.LambdaLR(opt, get_lr) for opt in optimizers]

    logdir = None
    if master_process:
        logdir = options.output_dir / "logs"
        logdir.mkdir(parents=True, exist_ok=True)
        logfile = logdir / f"{uuid.uuid4()}.txt"
        with logfile.open("w") as f:
            f.write("=" * 100 + "\n" + code + "=" * 100 + "\n")
            f.write(f"Running pytorch {torch.version.__version__} CUDA {torch.version.cuda}\n")
            f.write(json.dumps(dict(alpha=options.alpha, kappa0=options.kappa0, seed=options.seed,
                                    backend=options.backend, transform=transform,
                                    hyperparameters=vars(args))) + "\n")

    def log(line):
        if master_process:
            print(line, flush=True)
            with logfile.open("a") as f:
                f.write(line + "\n")

    alpha_history = []  # mean adaptive alpha over blocks, per step

    def mean_alpha():
        return sum(alpha_history) / len(alpha_history) if alpha_history else None

    def record(status, step, final_val_loss=None, step_avg_ms=None, val_curve=None):
        if master_process and options.result_file is not None:
            write_json(options.result_file, dict(
                status=status, alpha=options.alpha, kappa0=options.kappa0,
                matrix_lr=args.matrix_lr, seed=options.seed, mean_alpha=mean_alpha(),
                backend=options.backend, step=step, final_val_loss=final_val_loss,
                step_avg_ms=step_avg_ms, val_tokens=args.val_tokens, val_curve=val_curve,
                transform=transform,
                train_tokens=step * args.batch_size * args.sequence_length,
                wall_seconds=time.monotonic() - started, logdir=str(logdir),
            ))

    training_time_ms = 0.0
    torch.cuda.synchronize()
    t0 = time.time()
    train_loader.reset(options.train_start_shard)
    val_loss = None
    val_curve = {}
    for step in range(args.num_iterations + 1):
        last_step = step == args.num_iterations
        if step == 10:
            training_time_ms = 0.0
            t0 = time.time()
        timed_steps = float('nan') if step <= 11 else (step - 10) + 1
        if last_step or (args.val_loss_every > 0 and step % args.val_loss_every == 0):
            torch.cuda.synchronize()
            training_time_ms += 1000 * (time.time() - t0)
            model.eval()
            val_loader.reset()
            val_loss = torch.zeros((), device=device)
            for _ in range(val_steps):
                x_val, y_val = val_loader.next_batch()
                with torch.no_grad():
                    _, loss = model(x_val, y_val, return_logits=False)
                    val_loss += loss
            dist.all_reduce(val_loss, op=dist.ReduceOp.AVG)
            val_loss /= val_steps
            if not math.isfinite(val_loss.item()):
                record("diverged", step, val_curve=val_curve)
                raise FloatingPointError(f"nonfinite validation loss at step {step}")
            val_curve[step] = val_loss.item()
            log(f"step:{step}/{args.num_iterations} val_loss:{val_loss.item():.6f} "
                f"train_time:{training_time_ms:.0f}ms step_avg:{training_time_ms/(timed_steps-1):.2f}ms")
            torch.cuda.synchronize()
            t0 = time.time()
        if last_step:
            break
        if step == options.switch_step:
            optimizer2.set_transform(options.late_alpha, options.late_scale)
            log(f"step:{step} switching to alpha={options.late_alpha:g} scale={options.late_scale}")
        model.train()
        for i in range(1, train_accumulation_steps + 1):
            with ctx:
                _, loss = model(x, y, return_logits=False)
                train_loss = loss.detach()
            x, y = train_loader.next_batch()
            if i < train_accumulation_steps:
                with model.no_sync():
                    loss.backward()
            else:
                loss.backward()
        if not math.isfinite(train_loss.item()):
            record("diverged", step, val_curve=val_curve)
            raise FloatingPointError(f"nonfinite training loss at step {step}")
        for p in model.parameters():
            p.grad /= train_accumulation_steps
        for opt, sched in zip(optimizers, schedulers):
            opt.step()
            sched.step()
        model.zero_grad(set_to_none=True)
        alpha_note = ""
        if optimizer2.last_alphas:
            alpha_history.append(torch.stack(optimizer2.last_alphas).mean().item())
            alpha_note = f" mean_alpha:{alpha_history[-1]:.4f}"
        approx = training_time_ms + 1000 * (time.time() - t0)
        log(f"step:{step+1}/{args.num_iterations} train_loss:{train_loss.item():.4f} "
            f"train_time:{approx:.0f}ms step_avg:{approx/timed_steps:.2f}ms{alpha_note}")

    step_avg = training_time_ms / max(args.num_iterations - 10, 1)
    log(f"peak memory: {torch.cuda.max_memory_allocated() // 1024 // 1024} MiB")
    if master_process and options.save_checkpoint is not None:
        options.save_checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.save(base_model.state_dict(), options.save_checkpoint)
    record("completed", args.num_iterations, val_loss.item(), step_avg, val_curve)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
