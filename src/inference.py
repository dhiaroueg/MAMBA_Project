"""
inference.py — MAMBA Inference & Text Generation
==================================================
Command-line interface for:
  - Single-prompt text generation (all 4 modes)
  - Batch generation from a file
  - Behavior analysis of existing text
  - Comparative mode benchmarking
"""

import os
import sys
import json
import time
import argparse
from pathlib import Path
from typing import List, Optional, Dict

# Ensure src/ is importable when run directly
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from loguru import logger

from src.model import MAMBAModel, MAMBAConfig, GenerationOutput
from src.utils import (
    setup_logging,
    plot_behavior_dashboard,
    plot_entropy_timeline,
    save_json,
    format_duration,
)


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="MAMBA — Inference Script",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # ── Input ──
    parser.add_argument("--prompt", type=str,
                        default="The future of artificial intelligence",
                        help="Text prompt for generation")
    parser.add_argument("--prompt_file", type=str, default=None,
                        help="Path to a file with one prompt per line (batch mode)")

    # ── Model ──
    parser.add_argument("--model_path",  type=str, default=None,
                        help="Path to a saved MAMBA checkpoint directory. "
                             "Uses pretrained GPT-2 if not specified.")
    parser.add_argument("--model_name",  type=str, default="gpt2",
                        help="HuggingFace model name (used if model_path is None)")

    # ── Generation settings ──
    parser.add_argument("--mode", type=str, default="standard",
                        choices=["standard", "memory", "diffusion", "flow", "all"],
                        help="Generation mode. Use 'all' to benchmark all modes.")
    parser.add_argument("--max_new_tokens", type=int, default=200)
    parser.add_argument("--temperature",    type=float, default=0.85)

    # ── Analysis ──
    parser.add_argument("--analyze",  action="store_true",
                        help="Run behavior analysis on generated text")
    parser.add_argument("--save_output", action="store_true",
                        help="Save generation results to outputs/")

    # ── Output ──
    parser.add_argument("--output_dir", type=str, default="outputs/")
    parser.add_argument("--log_level",  type=str, default="INFO")

    return parser.parse_args()


# ---------------------------------------------------------------------------
# Single generation helper
# ---------------------------------------------------------------------------

def run_generation(
    model: MAMBAModel,
    prompt: str,
    mode: str,
    max_new_tokens: int,
    temperature: float,
    analyze: bool = False,
) -> Dict:
    """
    Generate text for one prompt in one mode, returning a result dict.
    """
    logger.info(f"[{mode.upper()}] Generating from prompt: \"{prompt[:60]}...\"")

    result = model.generate(
        prompt=prompt,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        mode=mode,
    )

    output = {
        "mode":       result.mode,
        "prompt":     result.prompt,
        "text":       result.text,
        "tokens":     result.tokens_generated,
        "time":       result.generation_time_s,
        "perplexity": result.perplexity,
        "memory":     result.memory_entries_used,
    }

    if analyze:
        analysis = model.analyze_behavior(result.text)
        output["entropy"]  = analysis["mean_entropy"]
        output["analysis"] = analysis

    return output


# ---------------------------------------------------------------------------
# Pretty-print helper
# ---------------------------------------------------------------------------

def print_result(result: Dict, width: int = 72) -> None:
    """Print a generation result to the console in a formatted block."""
    sep = "─" * width
    print(f"\n{sep}")
    print(f"  MODE        : {result['mode'].upper()}")
    print(f"  TOKENS      : {result['tokens']}")
    print(f"  TIME        : {result['time']}s")
    print(f"  PERPLEXITY  : {result['perplexity']}")
    if "entropy" in result:
        print(f"  ENTROPY     : {result['entropy']:.4f}")
    if result.get("memory", 0) > 0:
        print(f"  MEMORY USED : {result['memory']} entries")
    print(f"{sep}")
    print(f"\nPROMPT:\n  {result['prompt']}\n")
    print(f"GENERATED:\n{result['text']}")
    print(f"\n{sep}\n")


# ---------------------------------------------------------------------------
# Batch inference from file
# ---------------------------------------------------------------------------

def batch_inference(
    model: MAMBAModel,
    prompt_file: str,
    mode: str,
    max_new_tokens: int,
    temperature: float,
    output_dir: str,
) -> List[Dict]:
    """
    Read prompts from a text file (one per line) and generate for each.

    Returns:
        List of result dicts.
    """
    path = Path(prompt_file)
    if not path.exists():
        raise FileNotFoundError(f"Prompt file not found: {prompt_file}")

    prompts = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()
               if line.strip()]
    logger.info(f"Batch mode — {len(prompts)} prompts from {prompt_file}")

    results = []
    for i, prompt in enumerate(prompts, 1):
        logger.info(f"[{i}/{len(prompts)}] Processing...")
        r = run_generation(model, prompt, mode, max_new_tokens, temperature, analyze=True)
        results.append(r)
        print_result(r)

    # Save batch results
    out_path = os.path.join(output_dir, "batch_results.json")
    save_json({"results": results}, out_path)
    logger.success(f"Batch results saved → {out_path}")
    return results


# ---------------------------------------------------------------------------
# Benchmark all modes
# ---------------------------------------------------------------------------

def benchmark_all_modes(
    model: MAMBAModel,
    prompt: str,
    max_new_tokens: int,
    temperature: float,
    output_dir: str,
) -> List[Dict]:
    """
    Run generation in all 4 modes and produce a comparison dashboard.

    Returns:
        List of result dicts, one per mode.
    """
    modes = ["standard", "memory", "diffusion", "flow"]
    results = []

    for mode in modes:
        try:
            r = run_generation(model, prompt, mode, max_new_tokens, temperature, analyze=True)
            results.append(r)
            print_result(r)
        except Exception as exc:
            logger.error(f"Mode '{mode}' failed: {exc}")

    # Behavior dashboard
    if results:
        dashboard_path = os.path.join(output_dir, "behavior_dashboard.png")
        plot_behavior_dashboard(results, save_path=dashboard_path)
        logger.success(f"Dashboard saved → {dashboard_path}")

    # Save comparison JSON
    save_json({"prompt": prompt, "modes": results},
              os.path.join(output_dir, "mode_comparison.json"))
    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    setup_logging(args.output_dir, level=args.log_level)
    os.makedirs(args.output_dir, exist_ok=True)

    # ── Build model ──────────────────────────────────────────────────────
    device_str = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = MAMBAConfig(
        model_name=args.model_name,
        device=device_str,
        temperature=args.temperature,
    )
    model = MAMBAModel(cfg)

    if args.model_path:
        logger.info(f"Loading checkpoint from: {args.model_path}")
        try:
            model.load(args.model_path)
        except Exception as exc:
            logger.error(f"Could not load checkpoint: {exc}. Using pretrained weights.")

    logger.info(f"Model ready on {device_str.upper()}")

    # ── Dispatch ─────────────────────────────────────────────────────────
    if args.prompt_file:
        # Batch mode
        batch_inference(
            model, args.prompt_file, args.mode,
            args.max_new_tokens, args.temperature, args.output_dir,
        )

    elif args.mode == "all":
        # Benchmark all modes
        results = benchmark_all_modes(
            model, args.prompt,
            args.max_new_tokens, args.temperature, args.output_dir,
        )

        # Print summary table
        print("\n" + "═" * 72)
        print(f"{'MODE':<12} {'TOKENS':>8} {'TIME(s)':>10} {'PPL':>10} {'ENTROPY':>10}")
        print("─" * 72)
        for r in results:
            print(
                f"{r['mode']:<12} {r['tokens']:>8} {r['time']:>10.2f} "
                f"{r['perplexity']:>10.2f} {r.get('entropy', 0):>10.4f}"
            )
        print("═" * 72 + "\n")

    else:
        # Single generation
        result = run_generation(
            model, args.prompt, args.mode,
            args.max_new_tokens, args.temperature, args.analyze,
        )
        print_result(result)

        # Optional entropy plot
        if args.analyze and "analysis" in result:
            # Generate a simple per-token entropy using the tokenizer
            try:
                input_ids = model._encode(result["text"])
                with torch.no_grad():
                    outputs = model.base_model(input_ids)
                import torch.nn.functional as F
                probs = F.softmax(outputs.logits[0], dim=-1)  # (seq, vocab)
                log_probs = F.log_softmax(outputs.logits[0], dim=-1)
                ent_per_tok = -(probs * log_probs).sum(dim=-1).tolist()
                tokens = model.tokenizer.convert_ids_to_tokens(input_ids[0].tolist())
                plot_entropy_timeline(
                    ent_per_tok, tokens,
                    save_path=os.path.join(args.output_dir, "entropy_timeline.png"),
                )
            except Exception as exc:
                logger.warning(f"Entropy plot failed: {exc}")

        if args.save_output:
            save_json(result, os.path.join(args.output_dir, "generation_result.json"))
            txt_path = os.path.join(args.output_dir, "generated_text.txt")
            Path(txt_path).write_text(
                f"PROMPT:\n{result['prompt']}\n\nGENERATED:\n{result['text']}",
                encoding="utf-8"
            )
            logger.success(f"Output saved → {txt_path}")


if __name__ == "__main__":
    main()
