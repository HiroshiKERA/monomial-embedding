"""Train monomial and flat models on the polynomial cumulative-sum task.

Usage
-----
  python train.py                        # train both, compare
  python train.py --model mono           # monomial model only
  python train.py --model flat           # flat baseline only
  python train.py --epochs 50 --d 256    # larger model, more epochs

The monomial model (MultiFieldMonomialModel) compresses k+n_vars tokens into
one position via the structured embedding; the flat baseline (FlatSeq2Seq)
treats each token as a separate sequence position.  Same architecture
hyper-parameters, same training budget.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time

import torch
from torch.utils.data import DataLoader, Dataset

from model import (
    MultiFieldMonomialConfig,
    MultiFieldMonomialDataCollator,
    MultiFieldMonomialModel,
    build_vocab_config,
)
from flat_model import FlatDataCollator, FlatSeq2Seq


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class PolyDataset(Dataset):
    def __init__(self, path: str) -> None:
        with open(path) as f:
            self.items = [json.loads(line) for line in f]

    def __len__(self):  return len(self.items)
    def __getitem__(self, i): return self.items[i]


# ---------------------------------------------------------------------------
# Training helpers
# ---------------------------------------------------------------------------

def count_params(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def evaluate(model, items: list[dict], device: torch.device) -> float:
    model.eval()
    correct = 0
    with torch.no_grad():
        for item in items:
            pred = model.generate(item["input"])
            if pred.strip() == item["target"].strip():
                correct += 1
    return correct / len(items)


def train_model(
    model:      torch.nn.Module,
    loader:     DataLoader,
    test_items: list[dict],
    n_epochs:   int,
    lr:         float,
    device:     torch.device,
    name:       str,
    eval_every: int = 5,
) -> dict:
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=n_epochs * len(loader))

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    history = {"train_loss": [], "exact_match": [], "step_ms": [], "peak_mem_mb": 0.0}

    print(f"\n{'='*60}")
    print(f"  {name}   ({count_params(model):,} parameters)")
    print(f"{'='*60}")
    print(f"  {'epoch':>5}  {'loss':>8}  {'exact':>7}  {'step ms':>9}")
    print(f"  {'-'*38}")

    for epoch in range(1, n_epochs + 1):
        model.train()
        total_loss  = 0.0
        step_times: list[float] = []

        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            t0    = time.perf_counter()
            optimizer.zero_grad()
            out = model(**batch)
            out["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += out["loss"].item()
            step_times.append((time.perf_counter() - t0) * 1000)

        avg_loss = total_loss / len(loader)
        avg_ms   = sum(step_times) / len(step_times)
        history["train_loss"].append(avg_loss)
        history["step_ms"].append(avg_ms)

        if device.type == "cuda":
            history["peak_mem_mb"] = torch.cuda.max_memory_allocated(device) / 1024**2

        if epoch % eval_every == 0 or epoch == n_epochs or epoch == 1:
            exact = evaluate(model, test_items, device)
            history["exact_match"].append((epoch, exact))
            print(f"  {epoch:>5}  {avg_loss:>8.4f}  {100*exact:>6.1f}%  {avg_ms:>9.1f}")
        else:
            print(f"  {epoch:>5}  {avg_loss:>8.4f}            {avg_ms:>9.1f}")

    return history


# ---------------------------------------------------------------------------
# Model builders
# ---------------------------------------------------------------------------

def make_mono_model(tokenizer, coeff_tokens, exp_tokens, labels, var_names, args):
    cfg = MultiFieldMonomialConfig(
        tokenizer=tokenizer,
        coeff_tokens=coeff_tokens,
        exp_tokens=exp_tokens,
        labels=labels,
        var_names=var_names,
        d_model=args.d,
        n_heads=args.heads,
        n_enc_layers=args.layers,
        n_dec_layers=args.layers,
        dim_feedforward=args.d * 4,
        dropout=0.1,
        max_src_len=512,
        max_tgt_len=512,
    )
    return MultiFieldMonomialModel(cfg), MultiFieldMonomialDataCollator(cfg)


def make_flat_model(tokenizer, args):
    model = FlatSeq2Seq(
        tokenizer=tokenizer,
        d_model=args.d,
        n_heads=args.heads,
        n_enc_layers=args.layers,
        n_dec_layers=args.layers,
        dim_feedforward=args.d * 4,
        dropout=0.1,
        max_len=512,
    )
    return model, FlatDataCollator(tokenizer)


# ---------------------------------------------------------------------------
# Comparison table
# ---------------------------------------------------------------------------

def print_comparison(mono_h: dict, flat_h: dict,
                     mono_params: int, flat_params: int) -> None:
    mono_exact = mono_h["exact_match"][-1][1] if mono_h["exact_match"] else 0.0
    flat_exact = flat_h["exact_match"][-1][1] if flat_h["exact_match"] else 0.0
    mono_loss  = mono_h["train_loss"][-1]
    flat_loss  = flat_h["train_loss"][-1]
    mono_ms    = sum(mono_h["step_ms"]) / len(mono_h["step_ms"])
    flat_ms    = sum(flat_h["step_ms"]) / len(flat_h["step_ms"])
    mono_mem   = mono_h["peak_mem_mb"]
    flat_mem   = flat_h["peak_mem_mb"]

    # first epoch at which each model hit 50% exact match
    def first_epoch_above(exact_list, thresh=0.5):
        for ep, ex in exact_list:
            if ex >= thresh:
                return ep
        return None

    mono_ep50 = first_epoch_above(mono_h["exact_match"])
    flat_ep50 = first_epoch_above(flat_h["exact_match"])

    w = 14
    print(f"\n{'='*60}")
    print("  COMPARISON SUMMARY")
    print(f"{'='*60}")
    print(f"  {'Metric':<30} {'Mono':>{w}} {'Flat':>{w}}")
    print(f"  {'-'*58}")
    print(f"  {'Parameters':<30} {mono_params:>{w},} {flat_params:>{w},}")
    print(f"  {'Final train loss':<30} {mono_loss:>{w}.4f} {flat_loss:>{w}.4f}")
    print(f"  {'Final test exact match':<30} {100*mono_exact:>{w-1}.1f}% {100*flat_exact:>{w-1}.1f}%")
    print(f"  {'Epoch to 50% exact':<30} {str(mono_ep50 or 'N/A'):>{w}} {str(flat_ep50 or 'N/A'):>{w}}")
    print(f"  {'Avg step time (ms)':<30} {mono_ms:>{w}.1f} {flat_ms:>{w}.1f}")
    if mono_mem > 0:
        print(f"  {'Peak GPU memory (MB)':<30} {mono_mem:>{w}.0f} {flat_mem:>{w}.0f}")
    print(f"{'='*60}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model",    choices=["mono", "flat", "both"], default="both")
    ap.add_argument("--epochs",   type=int,   default=30)
    ap.add_argument("--n-train",  type=int,   default=10_000)
    ap.add_argument("--n-test",   type=int,   default=1_000)
    ap.add_argument("--d",        type=int,   default=128,  help="d_model")
    ap.add_argument("--heads",    type=int,   default=4,    help="attention heads")
    ap.add_argument("--layers",   type=int,   default=2,    help="enc/dec layers each")
    ap.add_argument("--batch",    type=int,   default=64)
    ap.add_argument("--lr",       type=float, default=3e-4)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--n-eval",   type=int,   default=200,  help="test items per eval")
    ap.add_argument("--data-dir", default="./data")
    ap.add_argument("--vocab",    default="./vocab.yaml")
    ap.add_argument("--device",   default="auto")
    ap.add_argument("--seed",     type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)

    # Device
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"Device: {device}")

    # Data — generate if missing
    train_path = os.path.join(args.data_dir, "train.jsonl")
    test_path  = os.path.join(args.data_dir, "test.jsonl")
    if not os.path.exists(train_path):
        print("Generating data...")
        os.makedirs(args.data_dir, exist_ok=True)
        import generate_data
        rng = random.Random(args.seed)
        import json as _json
        for path, n in [(train_path, args.n_train), (test_path, args.n_test)]:
            with open(path, "w") as f:
                for _ in range(n):
                    f.write(_json.dumps(generate_data.generate_sample(rng)) + "\n")
        print(f"  train: {args.n_train:,} | test: {args.n_test:,}")

    train_ds   = PolyDataset(train_path)
    test_items = PolyDataset(test_path).items[:args.n_eval]

    # Vocab
    var_names = ["x", "y"]
    tokenizer, coeff_tokens, exp_tokens, labels = build_vocab_config(args.vocab, var_names)
    print(f"Vocab size: {len(tokenizer)}  "
          f"(k={len(coeff_tokens)} fields, n_vars={len(exp_tokens)} vars)")
    print(f"Monomial width w = {len(coeff_tokens) + len(exp_tokens) + 1}")

    # Train
    mono_h = flat_h = None
    mono_params = flat_params = 0

    if args.model in ("mono", "both"):
        model, collator = make_mono_model(
            tokenizer, coeff_tokens, exp_tokens, labels, var_names, args)
        model.to(device)
        mono_params = count_params(model)
        loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                            collate_fn=collator, num_workers=0)
        mono_h = train_model(model, loader, test_items, args.epochs, args.lr,
                              device, "MultiFieldMonomialModel", args.eval_every)

    if args.model in ("flat", "both"):
        model, collator = make_flat_model(tokenizer, args)
        model.to(device)
        flat_params = count_params(model)
        loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                            collate_fn=collator, num_workers=0)
        flat_h = train_model(model, loader, test_items, args.epochs, args.lr,
                             device, "FlatSeq2Seq", args.eval_every)

    if args.model == "both":
        print_comparison(mono_h, flat_h, mono_params, flat_params)

    # Show a few examples from the last trained model
    print("\n--- Example predictions (last trained model) ---")
    with torch.no_grad():
        for item in test_items[:3]:
            pred = model.generate(item["input"])
            ok   = "✓" if pred.strip() == item["target"].strip() else "✗"
            print(f"  {ok}  in : {item['input'][:70]}")
            print(f"     tgt: {item['target'][:70]}")
            print(f"     out: {pred[:70]}")
            print()


if __name__ == "__main__":
    main()
