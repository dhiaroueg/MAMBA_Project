"""
preprocess.py — MAMBA Data Preprocessing Pipeline
====================================================
Handles loading, cleaning, chunking, and tokenising raw text data
for training the MAMBA model.
"""

import os
import re
import json
from pathlib import Path
from typing import List, Optional, Dict, Tuple

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import PreTrainedTokenizer, AutoTokenizer
from loguru import logger


# ---------------------------------------------------------------------------
# Text Cleaning Utilities
# ---------------------------------------------------------------------------

def clean_text(text: str) -> str:
    """
    Apply standard text cleaning:
      - Normalise unicode whitespace
      - Collapse multiple blank lines into one
      - Strip leading/trailing whitespace per paragraph

    Args:
        text: Raw input text string.

    Returns:
        Cleaned text string.
    """
    # Normalise Windows line endings
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Replace exotic whitespace (tabs, non-breaking spaces) with regular space
    text = re.sub(r"[^\S\n]+", " ", text)

    # Collapse 3+ consecutive blank lines into 2
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Strip each line
    lines = [line.strip() for line in text.split("\n")]
    text = "\n".join(lines)

    return text.strip()


def split_into_paragraphs(text: str, min_length: int = 50) -> List[str]:
    """
    Split text into paragraphs on double newlines, filtering out
    very short fragments.

    Args:
        text:       Input text.
        min_length: Minimum character length for a paragraph to be kept.

    Returns:
        List of paragraph strings.
    """
    paragraphs = text.split("\n\n")
    paragraphs = [p.strip() for p in paragraphs if len(p.strip()) >= min_length]
    return paragraphs


def chunk_text(
    text: str,
    chunk_size: int = 512,
    overlap: int = 64,
    tokenizer: Optional[PreTrainedTokenizer] = None,
) -> List[str]:
    """
    Split a long text into overlapping chunks of at most `chunk_size` tokens
    (or characters if no tokenizer is provided).

    Args:
        text:       Input text to chunk.
        chunk_size: Maximum number of tokens per chunk.
        overlap:    Number of overlapping tokens between consecutive chunks.
        tokenizer:  HuggingFace tokenizer. Falls back to word-level splitting
                    if None.

    Returns:
        List of text chunk strings.
    """
    if tokenizer is not None:
        tokens = tokenizer.encode(text, add_special_tokens=False)
        chunks_ids = []
        start = 0
        while start < len(tokens):
            end = min(start + chunk_size, len(tokens))
            chunks_ids.append(tokens[start:end])
            start += chunk_size - overlap
            if start >= len(tokens):
                break
        chunks = [tokenizer.decode(c, skip_special_tokens=True) for c in chunks_ids]
    else:
        # Word-level fallback
        words = text.split()
        chunks = []
        start = 0
        while start < len(words):
            end = min(start + chunk_size, len(words))
            chunks.append(" ".join(words[start:end]))
            start += chunk_size - overlap
    return chunks


# ---------------------------------------------------------------------------
# TextDataset — PyTorch Dataset for language modelling
# ---------------------------------------------------------------------------

class TextDataset(Dataset):
    """
    PyTorch Dataset that tokenises and yields overlapping chunks of text
    as (input_ids, labels) pairs suitable for causal language modelling.
    """

    def __init__(
        self,
        texts: List[str],
        tokenizer: PreTrainedTokenizer,
        max_length: int = 512,
        stride: int = 256,
    ):
        """
        Args:
            texts:      List of raw text strings.
            tokenizer:  HuggingFace tokenizer.
            max_length: Maximum sequence length in tokens.
            stride:     Stride for the sliding window (overlap = max_length - stride).
        """
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.examples: List[torch.Tensor] = []

        logger.info(f"Building TextDataset from {len(texts)} texts ...")
        self._build(texts, stride)
        logger.success(f"TextDataset ready — {len(self.examples)} examples.")

    def _build(self, texts: List[str], stride: int) -> None:
        """Tokenise all texts and create sliding-window examples."""
        for text in texts:
            encoded = self.tokenizer(
                text,
                truncation=False,
                return_attention_mask=False,
            )["input_ids"]

            # Sliding window
            for start in range(0, len(encoded), stride):
                end = start + self.max_length
                chunk = encoded[start:end]

                if len(chunk) < 16:  # Skip tiny leftover chunks
                    continue

                # Pad to max_length
                padding = self.max_length - len(chunk)
                chunk = chunk + [self.tokenizer.pad_token_id] * padding
                self.examples.append(torch.tensor(chunk, dtype=torch.long))

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        input_ids = self.examples[idx]
        # For causal LM, labels == input_ids (shifted inside the model)
        return {
            "input_ids": input_ids,
            "labels":    input_ids.clone(),
        }


# ---------------------------------------------------------------------------
# DataLoader factory
# ---------------------------------------------------------------------------

def build_dataloader(
    data_path: str,
    tokenizer: PreTrainedTokenizer,
    max_length: int = 512,
    batch_size: int = 4,
    shuffle: bool = True,
    num_workers: int = 0,
) -> Tuple[DataLoader, TextDataset]:
    """
    Load a text file, preprocess it, and return a DataLoader + dataset.

    Args:
        data_path:   Path to a plain-text (.txt) or JSONL (.jsonl) file.
        tokenizer:   HuggingFace tokenizer.
        max_length:  Maximum sequence length.
        batch_size:  Batch size for the DataLoader.
        shuffle:     Whether to shuffle the DataLoader.
        num_workers: Number of DataLoader worker processes.

    Returns:
        (dataloader, dataset) tuple.
    """
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {data_path}")

    logger.info(f"Loading data from: {data_path}")
    texts: List[str] = []

    if path.suffix == ".jsonl":
        with open(path, encoding="utf-8") as f:
            for line in f:
                record = json.loads(line)
                # Accept 'text', 'content', or 'body' keys
                for key in ("text", "content", "body"):
                    if key in record:
                        texts.append(str(record[key]))
                        break
    else:
        # Plain text — split on double newlines
        raw = path.read_text(encoding="utf-8")
        raw = clean_text(raw)
        texts = split_into_paragraphs(raw)

    if not texts:
        raise ValueError(f"No usable text found in {data_path}")

    logger.info(f"Loaded {len(texts)} text segments.")

    dataset = TextDataset(texts, tokenizer, max_length=max_length)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    return loader, dataset


# ---------------------------------------------------------------------------
# Statistics helper
# ---------------------------------------------------------------------------

def dataset_stats(dataset: TextDataset) -> Dict:
    """
    Compute summary statistics for a TextDataset.

    Returns:
        Dict with num_examples, mean_length, total_tokens.
    """
    lengths = [ex.ne(dataset.tokenizer.pad_token_id).sum().item()
               for ex in dataset.examples]
    return {
        "num_examples":  len(dataset),
        "mean_length":   round(sum(lengths) / max(len(lengths), 1), 1),
        "total_tokens":  sum(lengths),
    }


# ---------------------------------------------------------------------------
# CLI entrypoint for quick sanity-check
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="MAMBA Preprocessing Sanity Check")
    parser.add_argument("--data_path", default="data/sample_dataset.txt")
    parser.add_argument("--model_name", default="gpt2")
    parser.add_argument("--max_length", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=2)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    loader, dataset = build_dataloader(
        args.data_path,
        tokenizer,
        max_length=args.max_length,
        batch_size=args.batch_size,
    )

    stats = dataset_stats(dataset)
    print(f"\nDataset statistics: {stats}")

    batch = next(iter(loader))
    print(f"Batch input_ids shape : {batch['input_ids'].shape}")
    print(f"Sample decoded snippet: {tokenizer.decode(batch['input_ids'][0][:30])}")
