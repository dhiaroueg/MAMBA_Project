"""
train.py — MAMBA Training Script
==================================
Full training loop with:
  - Mixed-precision (AMP) support
  - Gradient clipping
  - Learning-rate scheduling
  - Checkpointing
  - TensorBoard logging
  - Evaluation on validation set
  - Behavior analysis after each epoch
"""

import os
import sys
import time
import argparse
from pathlib import Path

# Ensure src/ is importable when run directly
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.cuda.amp import GradScaler, autocast
from torch.utils.tensorboard import SummaryWriter
from transformers import AutoTokenizer
from tqdm import tqdm
from loguru import logger

from src.model import MAMBAModel, MAMBAConfig
from src.preprocess import build_dataloader, dataset_stats
from src.utils import (
    setup_logging,
    compute_perplexity,
    plot_training_curves,
    plot_memory_usage,
    memory_usage_mb,
    format_duration,
    save_json,
)


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="MAMBA — Training Script",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data_path",   default="data/sample_dataset.txt",
                        help="Path to training text file")
    parser.add_argument("--output_dir",  default="models/",
                        help="Directory to save checkpoints")
    parser.add_argument("--log_dir",     default="outputs/",
                        help="Directory for logs and plots")
    parser.add_argument("--model_name",  default="gpt2",
                        help="HuggingFace model name or path")
    parser.add_argument("--epochs",      type=int,   default=5)
    parser.add_argument("--batch_size",  type=int,   default=4)
    parser.add_argument("--max_length",  type=int,   default=256)
    parser.add_argument("--lr",          type=float, default=3e-4)
    parser.add_argument("--grad_clip",   type=float, default=1.0,
                        help="Gradient clipping max norm")
    parser.add_argument("--val_split",   type=float, default=0.1,
                        help="Fraction of data reserved for validation")
    parser.add_argument("--save_every",  type=int,   default=1,
                        help="Save checkpoint every N epochs")
    parser.add_argument("--warmup_steps",type=int,   default=100)
    parser.add_argument("--amp",         action="store_true",
                        help="Use automatic mixed precision (AMP)")
    parser.add_argument("--seed",        type=int,   default=42)
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Utility: linear warmup + cosine decay
# ---------------------------------------------------------------------------

def get_lr(step: int, warmup: int, max_lr: float, total_steps: int) -> float:
    """Linear warmup followed by cosine decay."""
    if step < warmup:
        return max_lr * step / max(warmup, 1)
    progress = (step - warmup) / max(total_steps - warmup, 1)
    return max_lr * 0.5 * (1 + torch.cos(torch.tensor(torch.pi * progress)).item())


# ---------------------------------------------------------------------------
# Training epoch
# ---------------------------------------------------------------------------

def train_epoch(
    model: MAMBAModel,
    loader,
    optimizer: AdamW,
    scaler: GradScaler,
    scheduler,
    device: torch.device,
    epoch: int,
    grad_clip: float,
    use_amp: bool,
    memory_log: list,
    writer: SummaryWriter,
    global_step_ref: list,   # mutable container [step]
) -> float:
    """
    Run one full training epoch.

    Returns:
        Mean training loss for the epoch.
    """
    model.base_model.train()
    total_loss = 0.0
    n_batches  = 0

    pbar = tqdm(loader, desc=f"Epoch {epoch}", leave=False, unit="batch")
    for batch in pbar:
        input_ids = batch["input_ids"].to(device)
        labels    = batch["labels"].to(device)

        with autocast(enabled=use_amp):
            outputs = model.base_model(input_ids=input_ids, labels=labels)
            loss = outputs.loss

        # Backprop
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        scheduler.step()

        step_loss = loss.item()
        total_loss += step_loss
        n_batches  += 1

        # TensorBoard + memory log
        gs = global_step_ref[0]
        writer.add_scalar("train/loss", step_loss, gs)
        writer.add_scalar("train/lr", scheduler.get_last_lr()[0], gs)
        memory_log.append({
            "step":           gs,
            "memory_entries": len(model.memory_bank),
            "ram_mb":         round(memory_usage_mb(), 1),
        })
        global_step_ref[0] += 1

        pbar.set_postfix(loss=f"{step_loss:.4f}", lr=f"{scheduler.get_last_lr()[0]:.2e}")

    return total_loss / max(n_batches, 1)


# ---------------------------------------------------------------------------
# Validation epoch
# ---------------------------------------------------------------------------

@torch.no_grad()
def val_epoch(
    model: MAMBAModel,
    loader,
    device: torch.device,
    use_amp: bool,
) -> float:
    """
    Run one full validation epoch.

    Returns:
        Mean validation loss.
    """
    model.base_model.eval()
    total_loss = 0.0
    n_batches  = 0

    for batch in tqdm(loader, desc="  Validation", leave=False, unit="batch"):
        input_ids = batch["input_ids"].to(device)
        labels    = batch["labels"].to(device)

        with autocast(enabled=use_amp):
            outputs = model.base_model(input_ids=input_ids, labels=labels)

        total_loss += outputs.loss.item()
        n_batches  += 1

    return total_loss / max(n_batches, 1)



# ---------------------------------------------------------------------------
# Main training entry point
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()

    # ── Setup ──────────────────────────────────────────────────────────────
    torch.manual_seed(args.seed)
    setup_logging(args.log_dir)
    os.makedirs(args.output_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=os.path.join(args.log_dir, "runs"))

    device_str = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Device: {device_str.upper()}")

    # ── Tokeniser + dataloaders ────────────────────────────────────────────
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    full_loader, full_dataset = build_dataloader(
        args.data_path, tokenizer,
        max_length=args.max_length,
        batch_size=args.batch_size,
        shuffle=False,
    )

    # Split into train / val
    n_total  = len(full_dataset)
    n_val    = max(1, int(n_total * args.val_split))
    n_train  = n_total - n_val
    train_ds, val_ds = torch.utils.data.random_split(
        full_dataset, [n_train, n_val],
        generator=torch.Generator().manual_seed(args.seed),
    )

    from torch.utils.data import DataLoader
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              pin_memory=(device_str == "cuda"))
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False,
                              pin_memory=(device_str == "cuda"))

    stats = dataset_stats(full_dataset)
    logger.info(f"Dataset: {stats}")
    logger.info(f"Train examples: {n_train} | Val examples: {n_val}")

    # ── Model ──────────────────────────────────────────────────────────────
    cfg   = MAMBAConfig(model_name=args.model_name, device=device_str,
                        max_length=args.max_length)
    model = MAMBAModel(cfg)
    device = torch.device(device_str)

    total_params = sum(p.numel() for p in model.parameters())
    trainable    = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Parameters: {total_params:,} total | {trainable:,} trainable")

    # ── Optimiser + scheduler ──────────────────────────────────────────────
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = len(train_loader) * args.epochs
    scheduler = CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=1e-6)
    scaler = GradScaler(enabled=args.amp and device_str == "cuda")

    # ── Training loop ──────────────────────────────────────────────────────
    train_losses: list = []
    val_losses:   list = []
    perplexities: list = []
    memory_log:   list = []
    global_step   = [0]
    best_val_loss = float("inf")

    logger.info(f"Starting training — {args.epochs} epochs, {total_steps} steps")
    wall_start = time.time()

    for epoch in range(1, args.epochs + 1):
        ep_start = time.time()

        # ── Train ──
        train_loss = train_epoch(
            model, train_loader, optimizer, scaler, scheduler,
            device, epoch, args.grad_clip, args.amp,
            memory_log, writer, global_step,
        )

        # ── Validate ──
        val_loss = val_epoch(model, val_loader, device, args.amp)
        ppl      = compute_perplexity(val_loss)

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        perplexities.append(ppl)

        writer.add_scalar("val/loss",       val_loss, epoch)
        writer.add_scalar("val/perplexity", ppl,      epoch)

        ep_duration = time.time() - ep_start
        logger.info(
            f"[Epoch {epoch:02d}/{args.epochs}] "
            f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
            f"PPL={ppl:.2f} | time={format_duration(ep_duration)}"
        )

        # ── Quick generation sample ──
        try:
            sample = model.generate("Memory augmentation allows", max_new_tokens=40)
            logger.info(f"  Sample: \"{sample.text[:120]}\"")
            writer.add_text("samples/generation", sample.text, epoch)
        except Exception as e:
            logger.warning(f"  Sample generation failed: {e}")

        # ── Save checkpoint ──
        if epoch % args.save_every == 0:
            ckpt_path = os.path.join(args.output_dir, f"mamba_epoch{epoch:02d}")
            model.save(ckpt_path)

        # ── Save best model ──
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            model.save(os.path.join(args.output_dir, "mamba_best"))
            logger.info(f"  ✓ New best model saved (val_loss={val_loss:.4f})")

    # ── Post-training ──────────────────────────────────────────────────────
    total_time = time.time() - wall_start
    logger.success(f"Training complete in {format_duration(total_time)}")

    # Save metrics
    metrics = {
        "epochs":       args.epochs,
        "train_losses": train_losses,
        "val_losses":   val_losses,
        "perplexities": perplexities,
        "best_val_loss": best_val_loss,
        "total_time_s": round(total_time, 1),
    }
    save_json(metrics, os.path.join(args.log_dir, "training_metrics.json"))

    # Generate plots
    plot_training_curves(train_losses, val_losses, perplexities,
                         save_path=os.path.join(args.log_dir, "training_curves.png"))
    if memory_log:
        plot_memory_usage(memory_log,
                          save_path=os.path.join(args.log_dir, "memory_usage.png"))

    writer.close()
    logger.success(f"Plots and metrics saved to {args.log_dir}")


if __name__ == "__main__":
    main()
