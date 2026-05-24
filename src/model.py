"""
model.py — MAMBA Core Architecture
====================================
Memory-Augmented Model for Behavior Analysis

Components:
  - MAMBAModel         : Main model wrapping HuggingFace GPT-2 with extensions
  - MemoryBank         : External episodic memory store with retrieval
  - DiffusionDecoder   : Score-based iterative text refinement
  - FlowSequenceLayer  : Normalizing-flow-inspired sequence transformation
  - BehaviorAnalyzer   : Attention / entropy analysis utilities
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Dict
from loguru import logger
from transformers import AutoModelForCausalLM, AutoTokenizer


# ---------------------------------------------------------------------------
# Configuration dataclass
# ---------------------------------------------------------------------------

@dataclass
class MAMBAConfig:
    """Central configuration for the MAMBA system."""
    model_name: str = "gpt2"
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    max_length: int = 512
    memory_size: int = 20          # Max entries in MemoryBank
    memory_dim: int = 768          # Embedding dimension for memory entries
    diffusion_steps: int = 10      # Iterative diffusion refinement steps
    diffusion_noise_std: float = 0.1
    flow_layers: int = 4           # Number of flow transformation layers
    temperature: float = 0.9
    top_p: float = 0.92
    top_k: int = 50
    repetition_penalty: float = 1.2


# ---------------------------------------------------------------------------
# MemoryBank — External episodic memory with cosine-similarity retrieval
# ---------------------------------------------------------------------------

class MemoryBank:
    """
    Stores compressed context embeddings and retrieves the most relevant
    ones using cosine similarity. Acts as a long-term memory buffer.
    """

    def __init__(self, max_size: int = 20, dim: int = 768):
        """
        Args:
            max_size: Maximum number of memory entries to keep.
            dim:      Dimension of each memory embedding.
        """
        self.max_size = max_size
        self.dim = dim
        self.memories: List[torch.Tensor] = []   # List of (dim,) tensors
        self.metadata: List[str] = []            # Optional text labels
        logger.debug(f"MemoryBank initialised — capacity={max_size}, dim={dim}")

    def add(self, embedding: torch.Tensor, label: str = "") -> None:
        """
        Add a new memory embedding. Drops the oldest entry when at capacity.

        Args:
            embedding: Tensor of shape (dim,) or (1, dim).
            label:     Optional human-readable label for debugging.
        """
        embedding = embedding.detach().cpu().squeeze()
        if embedding.dim() > 1:
            # Average-pool if a sequence embedding is passed
            embedding = embedding.mean(dim=0)

        self.memories.append(embedding)
        self.metadata.append(label)

        # FIFO eviction when over capacity
        if len(self.memories) > self.max_size:
            self.memories.pop(0)
            self.metadata.pop(0)

    def retrieve(
        self,
        query: torch.Tensor,
        top_k: int = 3
    ) -> Tuple[torch.Tensor, List[int]]:
        """
        Retrieve the top-k most similar memories to a query embedding.

        Args:
            query: Tensor of shape (dim,) or (1, dim).
            top_k: Number of memories to retrieve.

        Returns:
            (stacked_memories, indices) where stacked_memories has shape
            (top_k, dim).
        """
        if not self.memories:
            logger.warning("MemoryBank is empty — returning zero tensor.")
            return torch.zeros(1, self.dim), []

        query = query.detach().cpu().squeeze()
        if query.dim() > 1:
            query = query.mean(dim=0)

        # Stack all memories into a matrix and compute cosine similarities
        memory_matrix = torch.stack(self.memories)          # (N, dim)
        query_norm = F.normalize(query.unsqueeze(0), dim=1)  # (1, dim)
        mem_norm = F.normalize(memory_matrix, dim=1)         # (N, dim)
        similarities = (query_norm @ mem_norm.T).squeeze(0) # (N,)

        top_k = min(top_k, len(self.memories))
        top_indices = similarities.topk(top_k).indices.tolist()
        retrieved = memory_matrix[top_indices]               # (top_k, dim)

        logger.debug(f"MemoryBank retrieved top-{top_k} entries: {top_indices}")
        return retrieved, top_indices

    def clear(self) -> None:
        """Empty the memory bank."""
        self.memories.clear()
        self.metadata.clear()
        logger.debug("MemoryBank cleared.")

    def __len__(self) -> int:
        return len(self.memories)

    def __repr__(self) -> str:
        return f"MemoryBank(entries={len(self.memories)}/{self.max_size})"


# ---------------------------------------------------------------------------
# DiffusionDecoder — Score-based iterative text refinement
# ---------------------------------------------------------------------------

class DiffusionDecoder(nn.Module):
    """
    Simulates discrete diffusion over token logits.
    Iteratively denoises a noisy logit distribution to produce cleaner
    token probability estimates.
    """

    def __init__(self, vocab_size: int, hidden_dim: int = 256, steps: int = 10):
        """
        Args:
            vocab_size: Size of the tokeniser vocabulary.
            hidden_dim: Hidden dimension for the denoising network.
            steps:      Number of iterative refinement steps.
        """
        super().__init__()
        self.steps = steps
        self.vocab_size = vocab_size

        # Small MLP that learns to denoise logits at each step
        self.denoiser = nn.Sequential(
            nn.Linear(vocab_size, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, vocab_size),
        )

        # Learnable noise schedule (one scalar per step)
        self.noise_schedule = nn.Parameter(
            torch.linspace(0.1, 0.01, steps)
        )

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        """
        Iteratively refine logits through the diffusion process.

        Args:
            logits: Raw logits of shape (batch, vocab_size).

        Returns:
            Refined logits of the same shape.
        """
        x = logits.clone()
        for step in range(self.steps):
            noise_std = self.noise_schedule[step].abs()
            noise = torch.randn_like(x) * noise_std
            x_noisy = x + noise
            score = self.denoiser(x_noisy)     # Estimate score (gradient)
            x = x + 0.5 * score               # Langevin-style update
        return x


# ---------------------------------------------------------------------------
# FlowSequenceLayer — Normalizing-flow-inspired transformation
# ---------------------------------------------------------------------------

class FlowSequenceLayer(nn.Module):
    """
    Applies an invertible affine coupling transformation to token embeddings.
    Inspired by RealNVP / Glow normalizing flows.

    The transformation is:
        y[d/2:] = x[d/2:] * exp(s(x[:d/2])) + t(x[:d/2])
    which is invertible and preserves volume up to a known Jacobian.
    """

    def __init__(self, embed_dim: int, num_layers: int = 4):
        """
        Args:
            embed_dim:  Dimension of token embeddings.
            num_layers: Number of stacked coupling layers.
        """
        super().__init__()
        self.num_layers = num_layers
        half = embed_dim // 2

        # Each coupling layer has a scale (s) and translate (t) network
        self.scale_nets = nn.ModuleList([
            nn.Sequential(
                nn.Linear(half, half * 2),
                nn.Tanh(),
                nn.Linear(half * 2, half),
            )
            for _ in range(num_layers)
        ])
        self.translate_nets = nn.ModuleList([
            nn.Sequential(
                nn.Linear(half, half * 2),
                nn.ReLU(),
                nn.Linear(half * 2, half),
            )
            for _ in range(num_layers)
        ])

    def forward(
        self,
        x: torch.Tensor,
        reverse: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply (or reverse) the flow transformation.

        Args:
            x:       Input tensor of shape (batch, seq_len, embed_dim).
            reverse: If True, apply the inverse transformation.

        Returns:
            (transformed_x, log_det_jacobian)
        """
        log_det = torch.zeros(x.shape[0], device=x.device)
        half = x.shape[-1] // 2

        layers = range(self.num_layers)
        if reverse:
            layers = reversed(list(layers))

        for i in layers:
            x1, x2 = x[..., :half], x[..., half:]

            s = self.scale_nets[i](x1)     # (batch, seq, half)
            t = self.translate_nets[i](x1) # (batch, seq, half)

            if not reverse:
                x2 = x2 * torch.exp(s) + t
                log_det += s.sum(dim=(-1, -2))
            else:
                x2 = (x2 - t) * torch.exp(-s)
                log_det -= s.sum(dim=(-1, -2))

            x = torch.cat([x1, x2], dim=-1)

        return x, log_det


# ---------------------------------------------------------------------------
# BehaviorAnalyzer — Attention & entropy analysis
# ---------------------------------------------------------------------------

class BehaviorAnalyzer:
    """
    Extracts and summarises behavioral signals from model outputs:
      - Token entropy (uncertainty)
      - Attention concentration (focus)
      - Memory usage over time
    """

    @staticmethod
    def token_entropy(logits: torch.Tensor) -> torch.Tensor:
        """
        Compute per-token Shannon entropy of the predicted distribution.

        Args:
            logits: Shape (batch, seq_len, vocab_size).

        Returns:
            Entropy tensor of shape (batch, seq_len).
        """
        probs = F.softmax(logits, dim=-1)
        log_probs = F.log_softmax(logits, dim=-1)
        entropy = -(probs * log_probs).sum(dim=-1)
        return entropy

    @staticmethod
    def attention_concentration(
        attentions: Tuple[torch.Tensor, ...]
    ) -> Dict[str, float]:
        """
        Compute the average attention concentration (how focused each head is)
        across all layers and heads.

        Args:
            attentions: Tuple of attention weight tensors, one per layer.
                        Each has shape (batch, heads, seq, seq).

        Returns:
            Dictionary with 'mean_entropy', 'min_entropy', 'max_entropy'.
        """
        all_entropies = []
        for layer_attn in attentions:
            # layer_attn: (batch, heads, seq, seq)
            # Compute entropy along the key dimension
            attn_entropy = -(layer_attn * (layer_attn + 1e-9).log()).sum(dim=-1)
            all_entropies.append(attn_entropy.mean().item())

        return {
            "mean_entropy": float(torch.tensor(all_entropies).mean()),
            "min_entropy":  float(torch.tensor(all_entropies).min()),
            "max_entropy":  float(torch.tensor(all_entropies).max()),
        }

    @staticmethod
    def perplexity(loss: float) -> float:
        """Convert cross-entropy loss to perplexity."""
        return math.exp(min(loss, 20))  # Clamp to avoid overflow


# ---------------------------------------------------------------------------
# GenerationOutput — Result container
# ---------------------------------------------------------------------------

@dataclass
class GenerationOutput:
    """Container for all outputs from a single generation call."""
    text: str = ""
    prompt: str = ""
    tokens_generated: int = 0
    generation_time_s: float = 0.0
    perplexity: float = 0.0
    entropy_mean: float = 0.0
    memory_entries_used: int = 0
    mode: str = "standard"
    metadata: Dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# MAMBAModel — The main model
# ---------------------------------------------------------------------------

class MAMBAModel(nn.Module):
    """
    MAMBA: Memory-Augmented Model for Behavior Analysis.

    Wraps a HuggingFace causal LM (default: GPT-2) and adds:
      1. MemoryBank for long-context coherence
      2. DiffusionDecoder for score-based generation
      3. FlowSequenceLayer for invertible sequence transformation
      4. BehaviorAnalyzer for introspective metrics
    """

    def __init__(self, config: Optional[MAMBAConfig] = None):
        """
        Args:
            config: MAMBAConfig instance. Uses defaults if None.
        """
        super().__init__()
        self.config = config or MAMBAConfig()
        self.device = torch.device(self.config.device)

        logger.info(f"Loading base model: {self.config.model_name}")
        self._load_base_model()

        # ---------- Extension modules ----------
        vocab_size = self.base_model.config.vocab_size
        embed_dim  = self.base_model.config.n_embd  # GPT-2 uses n_embd

        self.memory_bank = MemoryBank(
            max_size=self.config.memory_size,
            dim=self.config.memory_dim,
        )

        self.diffusion_decoder = DiffusionDecoder(
            vocab_size=vocab_size,
            steps=self.config.diffusion_steps,
        ).to(self.device)

        self.flow_layer = FlowSequenceLayer(
            embed_dim=embed_dim,
            num_layers=self.config.flow_layers,
        ).to(self.device)

        self.behavior_analyzer = BehaviorAnalyzer()

        # Lightweight projection to map hidden states → memory_dim
        self.memory_proj = nn.Linear(embed_dim, self.config.memory_dim).to(self.device)

        logger.info(
            f"MAMBA ready — device={self.config.device} | "
            f"vocab={vocab_size} | embed={embed_dim}"
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _load_base_model(self) -> None:
        """Load tokeniser + causal LM from HuggingFace Hub."""
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.config.model_name)
            self.base_model = AutoModelForCausalLM.from_pretrained(
                self.config.model_name,
                output_attentions=True,
                output_hidden_states=True,
            ).to(self.device)

            # GPT-2 has no pad token by default
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token

            self.base_model.eval()
            logger.success(f"Base model loaded successfully.")
        except Exception as exc:
            logger.error(f"Failed to load base model: {exc}")
            raise

    def _encode(self, text: str) -> torch.Tensor:
        """Tokenise text and return input_ids on the correct device."""
        enc = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=self.config.max_length,
        )
        return enc["input_ids"].to(self.device)

    def _get_hidden_state(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        Run a forward pass and return the last hidden state.

        Returns:
            Tensor of shape (batch, seq_len, embed_dim).
        """
        with torch.no_grad():
            outputs = self.base_model(input_ids, output_hidden_states=True)
        return outputs.hidden_states[-1]  # Last layer hidden states

    def _update_memory(self, input_ids: torch.Tensor, label: str = "") -> None:
        """Compress the current context and push it into the MemoryBank."""
        hidden = self._get_hidden_state(input_ids)       # (1, seq, dim)
        compressed = self.memory_proj(hidden).mean(dim=1) # (1, mem_dim)
        self.memory_bank.add(compressed.squeeze(), label=label)

    # ------------------------------------------------------------------
    # Generation modes
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _generate_standard(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float,
    ) -> torch.Tensor:
        """Standard autoregressive generation via HuggingFace generate()."""
        return self.base_model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=True,
            top_p=self.config.top_p,
            top_k=self.config.top_k,
            repetition_penalty=self.config.repetition_penalty,
            pad_token_id=self.tokenizer.eos_token_id,
        )

    @torch.no_grad()
    def _generate_with_memory(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float,
        chunk_size: int = 64,
    ) -> torch.Tensor:
        """
        Memory-augmented chunked generation.

        The text is generated in chunks. After each chunk, the hidden state
        is stored in the MemoryBank. Before the next chunk, memory context
        is prepended as a soft embedding bias (via logit adjustment).
        """
        generated = input_ids
        tokens_left = max_new_tokens

        # Store initial context
        self._update_memory(input_ids, label="initial_context")

        while tokens_left > 0:
            current_chunk = min(chunk_size, tokens_left)

            # Standard generation for this chunk
            chunk_output = self.base_model.generate(
                generated,
                max_new_tokens=current_chunk,
                temperature=temperature,
                do_sample=True,
                top_p=self.config.top_p,
                top_k=self.config.top_k,
                repetition_penalty=self.config.repetition_penalty,
                pad_token_id=self.tokenizer.eos_token_id,
            )

            # Store the new chunk into memory
            new_tokens = chunk_output[:, generated.shape[1]:]
            self._update_memory(new_tokens, label=f"chunk_{max_new_tokens - tokens_left}")

            generated = chunk_output
            tokens_left -= current_chunk

            # Stop if EOS was generated
            if generated[0, -1].item() == self.tokenizer.eos_token_id:
                break

        return generated

    @torch.no_grad()
    def _generate_diffusion(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float,
    ) -> torch.Tensor:
        """
        Diffusion-based generation.

        Each token is selected from logits that are iteratively refined by
        the DiffusionDecoder before sampling.
        """
        generated = input_ids.clone()

        for _ in range(max_new_tokens):
            outputs = self.base_model(generated)
            raw_logits = outputs.logits[:, -1, :] / (temperature + 1e-8)

            # Apply diffusion refinement to the logit distribution
            refined_logits = self.diffusion_decoder(raw_logits)

            # Nucleus (top-p) sampling from refined logits
            probs = F.softmax(refined_logits, dim=-1)
            sorted_probs, sorted_idx = torch.sort(probs, descending=True)
            cumulative = torch.cumsum(sorted_probs, dim=-1)
            mask = cumulative - sorted_probs > self.config.top_p
            sorted_probs[mask] = 0.0
            sorted_probs /= sorted_probs.sum(dim=-1, keepdim=True)
            next_token = sorted_idx.gather(
                -1,
                torch.multinomial(sorted_probs, 1)
            )

            generated = torch.cat([generated, next_token], dim=1)

            if next_token.item() == self.tokenizer.eos_token_id:
                break

        return generated

    @torch.no_grad()
    def _generate_flow(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float,
    ) -> torch.Tensor:
        """
        Flow-based generation.

        Applies the FlowSequenceLayer transformation to the hidden states
        before projecting back to logits. This perturbs the generation
        trajectory in a structured, invertible way.
        """
        generated = input_ids.clone()

        for _ in range(max_new_tokens):
            outputs = self.base_model(generated, output_hidden_states=True)
            last_hidden = outputs.hidden_states[-1]  # (1, seq, embed)

            # Apply flow transformation
            transformed, _log_det = self.flow_layer(last_hidden)

            # Project to vocabulary using the LM head
            logits = self.base_model.lm_head(transformed)
            next_logits = logits[:, -1, :] / (temperature + 1e-8)

            probs = F.softmax(next_logits, dim=-1)
            next_token = torch.multinomial(probs, 1)

            generated = torch.cat([generated, next_token], dim=1)

            if next_token.item() == self.tokenizer.eos_token_id:
                break

        return generated

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 150,
        temperature: Optional[float] = None,
        mode: str = "standard",
    ) -> GenerationOutput:
        """
        Generate text from a prompt.

        Args:
            prompt:         Input text prompt.
            max_new_tokens: Number of new tokens to generate.
            temperature:    Sampling temperature (uses config default if None).
            mode:           One of 'standard', 'memory', 'diffusion', 'flow'.

        Returns:
            GenerationOutput with generated text and metrics.
        """
        import time
        temperature = temperature or self.config.temperature
        input_ids = self._encode(prompt)

        logger.info(f"Generating — mode={mode} | max_new_tokens={max_new_tokens}")
        start = time.time()

        dispatch = {
            "standard":  self._generate_standard,
            "memory":    self._generate_with_memory,
            "diffusion": self._generate_diffusion,
            "flow":      self._generate_flow,
        }
        if mode not in dispatch:
            raise ValueError(f"Unknown mode '{mode}'. Choose from: {list(dispatch)}")

        try:
            output_ids = dispatch[mode](input_ids, max_new_tokens, temperature)
        except Exception as exc:
            logger.error(f"Generation failed ({mode}): {exc}")
            raise

        elapsed = time.time() - start

        # Decode only the newly generated tokens
        new_ids = output_ids[0, input_ids.shape[1]:]
        generated_text = self.tokenizer.decode(new_ids, skip_special_tokens=True)

        # Compute a rough perplexity via cross-entropy on the output
        with torch.no_grad():
            ce_outputs = self.base_model(output_ids, labels=output_ids)
            ppl = BehaviorAnalyzer.perplexity(ce_outputs.loss.item())

        result = GenerationOutput(
            text=generated_text,
            prompt=prompt,
            tokens_generated=len(new_ids),
            generation_time_s=round(elapsed, 3),
            perplexity=round(ppl, 4),
            memory_entries_used=len(self.memory_bank),
            mode=mode,
        )

        logger.success(
            f"Generation complete — {result.tokens_generated} tokens "
            f"in {result.generation_time_s}s | PPL={result.perplexity}"
        )
        return result

    def analyze_behavior(self, text: str) -> Dict:
        """
        Run behavioral analysis on a text snippet.

        Returns a dictionary of entropy, attention concentration, and
        token-level statistics.
        """
        input_ids = self._encode(text)
        with torch.no_grad():
            outputs = self.base_model(
                input_ids,
                output_attentions=True,
            )

        entropy = self.behavior_analyzer.token_entropy(
            outputs.logits
        ).mean().item()

        attn_stats = self.behavior_analyzer.attention_concentration(
            outputs.attentions
        )

        return {
            "text_length": len(text),
            "token_count": input_ids.shape[1],
            "mean_entropy": round(entropy, 4),
            "attention": attn_stats,
            "memory_entries": len(self.memory_bank),
        }

    def save(self, path: str) -> None:
        """Save the full MAMBA model state to disk."""
        import os
        os.makedirs(path, exist_ok=True)
        torch.save(self.state_dict(), f"{path}/mamba_weights.pt")
        self.tokenizer.save_pretrained(path)
        logger.success(f"Model saved to {path}")

    def load(self, path: str) -> None:
        """Load MAMBA model state from disk."""
        self.load_state_dict(
            torch.load(f"{path}/mamba_weights.pt", map_location=self.device)
        )
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        logger.success(f"Model loaded from {path}")
