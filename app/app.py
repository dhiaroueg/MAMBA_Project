"""
app/app.py — MAMBA Gradio Web Interface
=========================================
Interactive web demo for the MAMBA text generation system.

Tabs:
  1. Text Generation    — Generate text in any mode
  2. Behavior Analysis  — Analyze a text snippet
  3. Mode Comparison    — Benchmark all 4 modes side-by-side
  4. Memory Inspector   — Inspect the current MemoryBank state
  5. About              — Project information
"""

import os
import sys
import time
import json
from pathlib import Path

# Ensure src/ is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import gradio as gr
from loguru import logger

from src.model import MAMBAModel, MAMBAConfig
from src.utils import (
    setup_logging,
    compute_perplexity,
    plot_behavior_dashboard,
    plot_entropy_timeline,
    plot_attention_heatmap,
)

# ---------------------------------------------------------------------------
# Initialise model (lazy, cached)
# ---------------------------------------------------------------------------

_model: MAMBAModel = None


def get_model() -> MAMBAModel:
    """Return the singleton MAMBAModel, loading it on first call."""
    global _model
    if _model is None:
        setup_logging("outputs")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        cfg = MAMBAConfig(device=device)
        logger.info("Loading MAMBA model for Gradio ...")
        _model = MAMBAModel(cfg)
        logger.success("MAMBA model ready.")
    return _model


# ---------------------------------------------------------------------------
# Tab 1 — Text Generation
# ---------------------------------------------------------------------------

def generate_text(
    prompt: str,
    mode: str,
    max_new_tokens: int,
    temperature: float,
    show_metrics: bool,
) -> tuple:
    """
    Generate text from a prompt.

    Returns:
        (generated_text, metrics_markdown)
    """
    if not prompt.strip():
        return "⚠️ Please enter a prompt.", ""

    model = get_model()
    try:
        result = model.generate(
            prompt=prompt,
            max_new_tokens=int(max_new_tokens),
            temperature=float(temperature),
            mode=mode,
        )
    except Exception as exc:
        logger.error(f"Generation error: {exc}")
        return f"❌ Generation failed: {exc}", ""

    # Build metrics markdown
    metrics_md = ""
    if show_metrics:
        metrics_md = f"""
### 📊 Generation Metrics

| Metric | Value |
|--------|-------|
| Mode | `{result.mode}` |
| Tokens Generated | {result.tokens_generated} |
| Generation Time | {result.generation_time_s} s |
| Perplexity | {result.perplexity:.2f} |
| Memory Entries | {result.memory_entries_used} |
"""

    return result.text, metrics_md


# ---------------------------------------------------------------------------
# Tab 2 — Behavior Analysis
# ---------------------------------------------------------------------------

def analyze_text(text: str) -> tuple:
    """
    Run behavioral analysis on input text.

    Returns:
        (analysis_markdown, entropy_plot_path)
    """
    if not text.strip():
        return "⚠️ Please enter text to analyse.", None

    model = get_model()
    try:
        analysis = model.analyze_behavior(text)
    except Exception as exc:
        return f"❌ Analysis failed: {exc}", None

    attn = analysis.get("attention", {})
    md = f"""
### 🧠 Behavior Analysis Report

| Metric | Value |
|--------|-------|
| Text Length (chars) | {analysis['text_length']} |
| Token Count | {analysis['token_count']} |
| Mean Entropy | {analysis['mean_entropy']:.4f} nats |
| Attention Mean Entropy | {attn.get('mean_entropy', 'N/A')} |
| Attention Min Entropy | {attn.get('min_entropy', 'N/A')} |
| Attention Max Entropy | {attn.get('max_entropy', 'N/A')} |
| Memory Bank Entries | {analysis['memory_entries']} |

**Interpretation:**
- **High entropy** → model is uncertain / generating diverse tokens
- **Low entropy** → model is confident / focused output
- **High attention entropy** → diffuse, broad attention pattern
- **Low attention entropy** → sharp, focused attention on few tokens
"""

    # Generate per-token entropy plot
    plot_path = None
    try:
        import torch.nn.functional as F
        input_ids = model._encode(text)
        with torch.no_grad():
            outputs = model.base_model(input_ids)
        probs    = F.softmax(outputs.logits[0], dim=-1)
        log_p    = F.log_softmax(outputs.logits[0], dim=-1)
        ent_vals = -(probs * log_p).sum(dim=-1).tolist()
        tokens   = model.tokenizer.convert_ids_to_tokens(input_ids[0].tolist())

        os.makedirs("outputs", exist_ok=True)
        plot_path = "outputs/gradio_entropy.png"
        plot_entropy_timeline(ent_vals, tokens, save_path=plot_path)
    except Exception as exc:
        logger.warning(f"Entropy plot generation skipped: {exc}")

    return md, plot_path


# ---------------------------------------------------------------------------
# Tab 3 — Mode Comparison
# ---------------------------------------------------------------------------

def compare_modes(
    prompt: str,
    max_new_tokens: int,
    temperature: float,
) -> tuple:
    """
    Generate from all 4 modes and return a comparison.

    Returns:
        (comparison_table_markdown, dashboard_plot_path)
    """
    if not prompt.strip():
        return "⚠️ Please enter a prompt.", None

    model = get_model()
    modes   = ["standard", "memory", "diffusion", "flow"]
    results = []

    for mode in modes:
        try:
            r = model.generate(
                prompt=prompt,
                max_new_tokens=int(max_new_tokens),
                temperature=float(temperature),
                mode=mode,
            )
            analysis = model.analyze_behavior(r.text)
            results.append({
                "mode":        r.mode,
                "perplexity":  r.perplexity,
                "tokens":      r.tokens_generated,
                "time":        r.generation_time_s,
                "entropy":     analysis["mean_entropy"],
                "text":        r.text,
            })
        except Exception as exc:
            logger.error(f"Mode '{mode}' failed in comparison: {exc}")
            results.append({
                "mode": mode, "perplexity": 0, "tokens": 0,
                "time": 0, "entropy": 0, "text": f"Error: {exc}",
            })

    # Build markdown table
    rows = "\n".join(
        f"| `{r['mode']}` | {r['tokens']} | {r['time']:.2f}s | "
        f"{r['perplexity']:.2f} | {r['entropy']:.4f} |"
        for r in results
    )
    table_md = f"""
### 🔀 Mode Comparison

| Mode | Tokens | Time | Perplexity | Entropy |
|------|--------|------|------------|---------|
{rows}

---
"""
    for r in results:
        table_md += f"\n**[{r['mode'].upper()}]**\n\n> {r['text'][:300]}...\n"

    # Dashboard plot
    dashboard_path = None
    try:
        os.makedirs("outputs", exist_ok=True)
        dashboard_path = "outputs/gradio_dashboard.png"
        plot_behavior_dashboard(results, save_path=dashboard_path)
    except Exception as exc:
        logger.warning(f"Dashboard plot skipped: {exc}")

    return table_md, dashboard_path


# ---------------------------------------------------------------------------
# Tab 4 — Memory Inspector
# ---------------------------------------------------------------------------

def inspect_memory() -> str:
    """Return a markdown summary of the current MemoryBank state."""
    model = get_model()
    mb = model.memory_bank

    if len(mb) == 0:
        return "🗂️ Memory bank is empty. Generate some text first!"

    lines = [
        f"### 🧠 Memory Bank Inspector",
        f"",
        f"**Entries:** {len(mb)} / {mb.max_size}",
        f"**Embedding dim:** {mb.dim}",
        f"",
        "| # | Label | Norm |",
        "|---|-------|------|",
    ]
    for i, (mem, label) in enumerate(zip(mb.memories, mb.metadata)):
        norm = mem.norm().item()
        lines.append(f"| {i} | `{label or '—'}` | {norm:.4f} |")

    lines += [
        "",
        "**Note:** Memory entries are compressed context embeddings used to "
        "improve long-context coherence in `memory` mode.",
    ]
    return "\n".join(lines)


def clear_memory() -> str:
    """Clear the MemoryBank and return confirmation."""
    model = get_model()
    model.memory_bank.clear()
    return "✅ Memory bank cleared."


# ---------------------------------------------------------------------------
# Build the Gradio interface
# ---------------------------------------------------------------------------

def build_interface() -> gr.Blocks:
    """Construct and return the full Gradio Blocks interface."""

    with gr.Blocks(
        title="🐍 MAMBA — Memory-Augmented Model for Behavior Analysis",
        theme=gr.themes.Soft(primary_hue="indigo", secondary_hue="purple"),
    ) as demo:

        gr.Markdown("""
# 🐍 MAMBA
### Memory-Augmented Model for Behavior Analysis

A PyTorch + HuggingFace AI project featuring **4 generation modes**,
**memory augmentation**, **diffusion decoding**, **flow-based sequences**,
and real-time **behavior analysis**.
        """)

        # ── Tab 1: Text Generation ──────────────────────────────────────
        with gr.Tab("✍️ Text Generation"):
            with gr.Row():
                with gr.Column(scale=2):
                    prompt_box = gr.Textbox(
                        label="Prompt",
                        placeholder="Enter your prompt here...",
                        lines=4,
                        value="The future of artificial intelligence is",
                    )
                    with gr.Row():
                        mode_radio = gr.Radio(
                            choices=["standard", "memory", "diffusion", "flow"],
                            value="standard",
                            label="Generation Mode",
                        )
                    with gr.Row():
                        max_tokens_slider = gr.Slider(
                            minimum=20, maximum=500, value=150, step=10,
                            label="Max New Tokens",
                        )
                        temperature_slider = gr.Slider(
                            minimum=0.1, maximum=2.0, value=0.85, step=0.05,
                            label="Temperature",
                        )
                    show_metrics_cb = gr.Checkbox(label="Show Metrics", value=True)
                    generate_btn = gr.Button("🚀 Generate", variant="primary", size="lg")

                with gr.Column(scale=3):
                    gen_output = gr.Textbox(
                        label="Generated Text",
                        lines=12,
                        interactive=False,
                    )
                    metrics_output = gr.Markdown()

            generate_btn.click(
                fn=generate_text,
                inputs=[prompt_box, mode_radio, max_tokens_slider,
                        temperature_slider, show_metrics_cb],
                outputs=[gen_output, metrics_output],
            )

            gr.Markdown("""
**Mode descriptions:**
- **standard** — Classic autoregressive sampling
- **memory** — Chunked generation with MemoryBank for long coherence
- **diffusion** — Score-based iterative logit refinement
- **flow** — Normalizing-flow transformed hidden states
            """)

        # ── Tab 2: Behavior Analysis ────────────────────────────────────
        with gr.Tab("📊 Behavior Analysis"):
            with gr.Row():
                with gr.Column():
                    analyze_input = gr.Textbox(
                        label="Text to Analyse",
                        placeholder="Paste any text here to analyse its behavior metrics...",
                        lines=6,
                    )
                    analyze_btn = gr.Button("🔍 Analyse", variant="primary")

                with gr.Column():
                    analysis_output = gr.Markdown()

            entropy_plot = gr.Image(label="Token Entropy Timeline", type="filepath")

            analyze_btn.click(
                fn=analyze_text,
                inputs=[analyze_input],
                outputs=[analysis_output, entropy_plot],
            )

        # ── Tab 3: Mode Comparison ──────────────────────────────────────
        with gr.Tab("🔀 Mode Comparison"):
            gr.Markdown("Compare all 4 generation modes on the same prompt.")
            with gr.Row():
                cmp_prompt = gr.Textbox(
                    label="Prompt",
                    value="Memory is the foundation of intelligence",
                    lines=3,
                )
                with gr.Column():
                    cmp_tokens = gr.Slider(20, 200, value=80, step=10,
                                           label="Max New Tokens")
                    cmp_temp   = gr.Slider(0.1, 2.0, value=0.9, step=0.05,
                                           label="Temperature")
            cmp_btn = gr.Button("⚡ Compare All Modes", variant="primary", size="lg")

            cmp_table   = gr.Markdown()
            cmp_dashboard = gr.Image(label="Behavior Dashboard", type="filepath")

            cmp_btn.click(
                fn=compare_modes,
                inputs=[cmp_prompt, cmp_tokens, cmp_temp],
                outputs=[cmp_table, cmp_dashboard],
            )

        # ── Tab 4: Memory Inspector ─────────────────────────────────────
        with gr.Tab("🧠 Memory Inspector"):
            gr.Markdown("Inspect the current state of the MAMBA MemoryBank.")
            with gr.Row():
                inspect_btn = gr.Button("🔎 Inspect Memory", variant="secondary")
                clear_btn   = gr.Button("🗑️ Clear Memory",   variant="stop")
            mem_output = gr.Markdown()

            inspect_btn.click(fn=inspect_memory, outputs=[mem_output])
            clear_btn.click(fn=clear_memory, outputs=[mem_output])

        # ── Tab 5: About ────────────────────────────────────────────────
        with gr.Tab("ℹ️ About"):
            gr.Markdown("""
## About MAMBA

**MAMBA** (**M**emory **A**ugmentation · **M**odel for **B**ehavior **A**nalysis)
is a research-grade AI project built on **PyTorch** and **HuggingFace Transformers**.

### Architecture

```
MAMBAModel
├── base_model        HuggingFace GPT-2 (causal LM)
├── MemoryBank        External episodic memory (cosine retrieval)
├── DiffusionDecoder  Iterative logit refinement (Langevin dynamics)
├── FlowSequenceLayer Invertible affine coupling (RealNVP-style)
└── BehaviorAnalyzer  Entropy + attention analysis utilities
```

### Generation Modes

| Mode | Description |
|------|-------------|
| `standard`  | Autoregressive sampling (nucleus / top-k) |
| `memory`    | Chunked generation with MemoryBank context |
| `diffusion` | DiffusionDecoder refines logits before sampling |
| `flow`      | FlowSequenceLayer transforms hidden states |

### Tech Stack
- **PyTorch** ≥ 2.0
- **HuggingFace Transformers** ≥ 4.35
- **Gradio** ≥ 4.0
- **CUDA** (optional, auto-detected)

### Repository
```
MAMBA_Project/
├── src/       model.py · preprocess.py · train.py · inference.py · utils.py
├── app/       app.py (this file)
├── data/      sample_dataset.txt
├── models/    checkpoints
└── outputs/   plots, logs, generated text
```
            """)

    return demo


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="MAMBA Gradio App")
    parser.add_argument("--host",  default="0.0.0.0")
    parser.add_argument("--port",  type=int, default=7860)
    parser.add_argument("--share", action="store_true",
                        help="Create a public Gradio share link")
    args = parser.parse_args()

    # Pre-load the model before launching
    logger.info("Pre-loading MAMBA model ...")
    get_model()

    demo = build_interface()
    demo.launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        show_error=True,
        inbrowser=False,
    )
