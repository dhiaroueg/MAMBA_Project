"""
utils.py — MAMBA Utilities
============================
Metrics computation, visualisation helpers, logging setup, and
miscellaneous utilities shared across the project.
"""

import os
import math
import json
import time
from pathlib import Path
from typing import List, Dict, Optional, Tuple

import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for headless environments
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from loguru import logger


# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

def setup_logging(log_dir: str = "outputs", level: str = "INFO") -> None:
    """
    Configure Loguru with both a rich console sink and a rotating file sink.

    Args:
        log_dir: Directory where log files are written.
        level:   Minimum log level for the console sink.
    """
    os.makedirs(log_dir, exist_ok=True)
    log_file = Path(log_dir) / "mamba_{time:YYYY-MM-DD}.log"

    # Remove default sink
    logger.remove()

    # Console (coloured, concise)
    logger.add(
        sink=lambda msg: print(msg, end=""),
        format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | {message}",
        level=level,
        colorize=True,
    )

    # File (detailed, rotating at 10 MB)
    logger.add(
        str(log_file),
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {module}:{line} — {message}",
        level="DEBUG",
        rotation="10 MB",
        retention="14 days",
        compression="zip",
    )

    logger.info(f"Logging initialised — file: {log_file}")


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_perplexity(loss: float) -> float:
    """Compute perplexity from mean cross-entropy loss."""
    return math.exp(min(loss, 20))


def compute_bleu(reference: str, hypothesis: str, n: int = 4) -> float:
    """
    Compute sentence-level BLEU score (pure Python, no NLTK dependency).

    Args:
        reference:  Ground-truth text.
        hypothesis: Generated text.
        n:          Maximum n-gram order.

    Returns:
        BLEU score in [0, 1].
    """
    ref_tokens = reference.lower().split()
    hyp_tokens = hypothesis.lower().split()

    if not hyp_tokens:
        return 0.0

    # Brevity penalty
    bp = min(1.0, math.exp(1 - len(ref_tokens) / max(len(hyp_tokens), 1)))

    scores = []
    for k in range(1, n + 1):
        ref_ngrams: Dict[tuple, int] = {}
        for i in range(len(ref_tokens) - k + 1):
            gram = tuple(ref_tokens[i:i + k])
            ref_ngrams[gram] = ref_ngrams.get(gram, 0) + 1

        matches = 0
        total = max(len(hyp_tokens) - k + 1, 0)
        if total == 0:
            continue

        counted: Dict[tuple, int] = {}
        for i in range(total):
            gram = tuple(hyp_tokens[i:i + k])
            if ref_ngrams.get(gram, 0) > counted.get(gram, 0):
                matches += 1
                counted[gram] = counted.get(gram, 0) + 1

        precision = matches / total
        scores.append(math.log(precision + 1e-9))

    if not scores:
        return 0.0
    return bp * math.exp(sum(scores) / len(scores))


def token_entropy(logits: torch.Tensor) -> float:
    """
    Compute mean Shannon entropy across all tokens in a logit tensor.

    Args:
        logits: Shape (batch, seq_len, vocab_size) or (seq_len, vocab_size).

    Returns:
        Mean entropy value as a Python float.
    """
    if logits.dim() == 2:
        logits = logits.unsqueeze(0)
    probs = torch.softmax(logits, dim=-1)
    log_probs = torch.log_softmax(logits, dim=-1)
    entropy = -(probs * log_probs).sum(dim=-1)  # (batch, seq_len)
    return entropy.mean().item()


def memory_usage_mb() -> float:
    """Return current GPU memory usage in MB, or CPU RAM usage if no GPU."""
    if torch.cuda.is_available():
        return torch.cuda.memory_allocated() / 1024 ** 2
    import psutil
    return psutil.Process(os.getpid()).memory_info().rss / 1024 ** 2


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------

def plot_training_curves(
    train_losses: List[float],
    val_losses: Optional[List[float]] = None,
    perplexities: Optional[List[float]] = None,
    save_path: str = "outputs/training_curves.png",
) -> str:
    """
    Plot and save training loss (and optional validation loss / perplexity) curves.

    Args:
        train_losses:  List of per-epoch training losses.
        val_losses:    Optional validation losses.
        perplexities:  Optional perplexity values.
        save_path:     Output file path.

    Returns:
        Absolute path of the saved figure.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    n_plots = 1 + (val_losses is not None) + (perplexities is not None)
    fig, axes = plt.subplots(1, max(n_plots, 1), figsize=(6 * n_plots, 4))
    if n_plots == 1:
        axes = [axes]

    sns.set_style("darkgrid")
    epochs = list(range(1, len(train_losses) + 1))

    # Training loss
    axes[0].plot(epochs, train_losses, marker="o", color="#4C9BE8", linewidth=2, label="Train Loss")
    if val_losses:
        axes[0].plot(epochs, val_losses, marker="s", color="#E84C4C", linewidth=2, label="Val Loss")
        axes[0].legend()
    axes[0].set_title("Loss Curves", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")

    idx = 1
    if perplexities:
        axes[idx].plot(epochs[:len(perplexities)], perplexities,
                       marker="^", color="#50C878", linewidth=2)
        axes[idx].set_title("Perplexity", fontsize=13, fontweight="bold")
        axes[idx].set_xlabel("Epoch")
        axes[idx].set_ylabel("PPL")
        idx += 1

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Training curves saved → {save_path}")
    return os.path.abspath(save_path)


def plot_attention_heatmap(
    attention_weights: np.ndarray,
    tokens: List[str],
    save_path: str = "outputs/attention_heatmap.png",
    title: str = "Attention Heatmap",
) -> str:
    """
    Plot a heatmap of attention weights.

    Args:
        attention_weights: 2-D array of shape (seq_len, seq_len).
        tokens:            List of token strings for axis labels.
        save_path:         Output file path.
        title:             Figure title.

    Returns:
        Absolute path of the saved figure.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    seq_len = attention_weights.shape[0]

    # Truncate tokens to match matrix
    tokens = tokens[:seq_len]

    fig, ax = plt.subplots(figsize=(max(8, seq_len * 0.6), max(6, seq_len * 0.5)))
    sns.heatmap(
        attention_weights,
        ax=ax,
        cmap="Blues",
        xticklabels=tokens,
        yticklabels=tokens,
        annot=(seq_len <= 20),
        fmt=".2f",
        linewidths=0.3,
    )
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel("Key")
    ax.set_ylabel("Query")
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Attention heatmap saved → {save_path}")
    return os.path.abspath(save_path)


def plot_entropy_timeline(
    entropies: List[float],
    labels: Optional[List[str]] = None,
    save_path: str = "outputs/entropy_timeline.png",
) -> str:
    """
    Plot token-level entropy over a generated sequence.

    Args:
        entropies: List of per-token entropy values.
        labels:    Optional list of token strings for x-axis.
        save_path: Output file path.

    Returns:
        Absolute path of the saved figure.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    x = list(range(len(entropies)))

    fig, ax = plt.subplots(figsize=(max(10, len(entropies) * 0.4), 4))
    ax.fill_between(x, entropies, alpha=0.3, color="#9B59B6")
    ax.plot(x, entropies, color="#9B59B6", linewidth=1.5)
    ax.axhline(np.mean(entropies), color="#E74C3C", linestyle="--",
               linewidth=1.2, label=f"Mean = {np.mean(entropies):.2f}")

    if labels and len(labels) == len(entropies):
        step = max(1, len(labels) // 20)
        ax.set_xticks(x[::step])
        ax.set_xticklabels(labels[::step], rotation=45, ha="right", fontsize=7)

    ax.set_title("Token Entropy Timeline", fontsize=13, fontweight="bold")
    ax.set_xlabel("Token Position")
    ax.set_ylabel("Entropy (nats)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Entropy timeline saved → {save_path}")
    return os.path.abspath(save_path)


def plot_memory_usage(
    memory_log: List[Dict],
    save_path: str = "outputs/memory_usage.png",
) -> str:
    """
    Plot memory-bank size and RAM/VRAM usage over training steps.

    Args:
        memory_log: List of dicts with keys 'step', 'memory_entries', 'ram_mb'.
        save_path:  Output file path.

    Returns:
        Absolute path of the saved figure.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    steps   = [e["step"] for e in memory_log]
    entries = [e.get("memory_entries", 0) for e in memory_log]
    ram     = [e.get("ram_mb", 0) for e in memory_log]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)

    ax1.step(steps, entries, color="#2ECC71", linewidth=2, where="post")
    ax1.set_ylabel("Memory Bank Entries")
    ax1.set_title("Memory & Resource Usage", fontsize=13, fontweight="bold")
    ax1.set_ylim(bottom=0)

    ax2.plot(steps, ram, color="#E67E22", linewidth=1.5)
    ax2.fill_between(steps, ram, alpha=0.2, color="#E67E22")
    ax2.set_ylabel("RAM / VRAM (MB)")
    ax2.set_xlabel("Step")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Memory usage plot saved → {save_path}")
    return os.path.abspath(save_path)


def plot_behavior_dashboard(
    generation_outputs: List[Dict],
    save_path: str = "outputs/behavior_dashboard.png",
) -> str:
    """
    Create a multi-panel behavior analysis dashboard.

    Args:
        generation_outputs: List of dicts with keys:
                            'mode', 'perplexity', 'tokens', 'time', 'entropy'
        save_path:          Output file path.

    Returns:
        Absolute path of the saved figure.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    modes       = [g["mode"] for g in generation_outputs]
    perplexities = [g.get("perplexity", 0) for g in generation_outputs]
    tokens      = [g.get("tokens", 0) for g in generation_outputs]
    times       = [g.get("time", 0) for g in generation_outputs]
    entropies   = [g.get("entropy", 0) for g in generation_outputs]

    colors = ["#3498DB", "#E74C3C", "#2ECC71", "#9B59B6"]
    bar_colors = [colors[i % len(colors)] for i in range(len(modes))]

    fig = plt.figure(figsize=(14, 8))
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

    # ── Perplexity ──
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.bar(modes, perplexities, color=bar_colors)
    ax0.set_title("Perplexity by Mode", fontweight="bold")
    ax0.set_ylabel("PPL")

    # ── Tokens Generated ──
    ax1 = fig.add_subplot(gs[0, 1])
    ax1.bar(modes, tokens, color=bar_colors)
    ax1.set_title("Tokens Generated", fontweight="bold")
    ax1.set_ylabel("Count")

    # ── Generation Time ──
    ax2 = fig.add_subplot(gs[0, 2])
    ax2.bar(modes, times, color=bar_colors)
    ax2.set_title("Generation Time (s)", fontweight="bold")
    ax2.set_ylabel("Seconds")

    # ── Entropy ──
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.bar(modes, entropies, color=bar_colors)
    ax3.set_title("Mean Entropy", fontweight="bold")
    ax3.set_ylabel("Nats")

    # ── Tokens/Second ──
    ax4 = fig.add_subplot(gs[1, 1])
    tps = [t / max(s, 0.001) for t, s in zip(tokens, times)]
    ax4.bar(modes, tps, color=bar_colors)
    ax4.set_title("Throughput (tokens/s)", fontweight="bold")
    ax4.set_ylabel("tok/s")

    # ── Radar / spider summary ──
    ax5 = fig.add_subplot(gs[1, 2])
    if len(generation_outputs) >= 2:
        _scatter_perplexity_entropy(ax5, entropies, perplexities, modes, bar_colors)
    else:
        ax5.text(0.5, 0.5, "Need ≥2 modes\nfor scatter", ha="center", va="center")
        ax5.set_title("Entropy vs PPL", fontweight="bold")

    plt.suptitle("MAMBA Behavior Dashboard", fontsize=15, fontweight="bold", y=1.01)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Behavior dashboard saved → {save_path}")
    return os.path.abspath(save_path)


def _scatter_perplexity_entropy(ax, entropies, perplexities, modes, colors):
    for i, (e, p, m) in enumerate(zip(entropies, perplexities, modes)):
        ax.scatter(e, p, color=colors[i % len(colors)], s=120, zorder=3)
        ax.annotate(m, (e, p), textcoords="offset points", xytext=(5, 5), fontsize=8)
    ax.set_xlabel("Entropy")
    ax.set_ylabel("PPL")
    ax.set_title("Entropy vs PPL", fontweight="bold")
    ax.grid(True, alpha=0.3)


# ---------------------------------------------------------------------------
# JSON / checkpoint helpers
# ---------------------------------------------------------------------------

def save_json(data: Dict, path: str) -> None:
    """Serialise a dictionary to JSON."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    logger.debug(f"JSON saved → {path}")


def load_json(path: str) -> Dict:
    """Load a JSON file."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def format_duration(seconds: float) -> str:
    """Format a duration in seconds as a human-readable string."""
    if seconds < 60:
        return f"{seconds:.1f}s"
    m, s = divmod(int(seconds), 60)
    if m < 60:
        return f"{m}m {s}s"
    h, m = divmod(m, 60)
    return f"{h}h {m}m {s}s"


# ---------------------------------------------------------------------------
# CLI: Quick evaluation + visualization
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

    parser = argparse.ArgumentParser(description="MAMBA Utils — Demo Plots")
    parser.add_argument("--demo", action="store_true", help="Generate demo plots")
    args = parser.parse_args()

    setup_logging()

    if args.demo:
        logger.info("Generating demo plots ...")

        # Fake training data
        train_losses = [3.2, 2.8, 2.5, 2.3, 2.1, 2.0, 1.95, 1.91]
        val_losses   = [3.4, 3.0, 2.7, 2.5, 2.35, 2.25, 2.2, 2.18]
        ppls         = [compute_perplexity(l) for l in val_losses]

        plot_training_curves(train_losses, val_losses, ppls)

        # Fake entropy data
        np.random.seed(42)
        entropies = np.clip(np.random.randn(40) * 0.8 + 4.5, 1, 8).tolist()
        plot_entropy_timeline(entropies)

        # Fake memory log
        memory_log = [
            {"step": i * 10, "memory_entries": min(i, 20), "ram_mb": 300 + i * 5}
            for i in range(20)
        ]
        plot_memory_usage(memory_log)

        # Fake behavior dashboard
        gen_outputs = [
            {"mode": "standard",  "perplexity": 45.2, "tokens": 150, "time": 2.1, "entropy": 4.2},
            {"mode": "memory",    "perplexity": 38.7, "tokens": 200, "time": 3.5, "entropy": 4.6},
            {"mode": "diffusion", "perplexity": 52.1, "tokens": 130, "time": 5.2, "entropy": 3.9},
            {"mode": "flow",      "perplexity": 48.3, "tokens": 145, "time": 4.0, "entropy": 4.4},
        ]
        plot_behavior_dashboard(gen_outputs)

        logger.success("All demo plots saved to outputs/")
