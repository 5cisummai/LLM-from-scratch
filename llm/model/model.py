from dataclasses import dataclass

from llm.model.recurrence import run_decoder
from torch.utils.checkpoint import checkpoint

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .normalization import RMSNorm
from .block import DecoderBlock
from .cache import ModelCache
from .config import ModelConfig


@dataclass
class ModelOutput:
    logits: Tensor
    loss: Tensor | None
    mtp_logits: tuple[Tensor, ...]
    cache: ModelCache | None


def prediction_loss(logits, labels, distance):
    targets = labels[:, distance:].reshape(-1)
    scores = logits[:, :-distance].reshape(-1, logits.size(-1))
    total = F.cross_entropy(scores.float(), targets, ignore_index=-100, reduction="sum")
    return total / (targets != -100).sum().clamp_min(1)


class LanguageModel(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(config.vocab_size, config.d_model)
        pattern = config.layer_pattern
        self.layers = nn.ModuleList(
            DecoderBlock(config, pattern[i % len(pattern)]) for i in range(config.n_layers)
        )
        if config.recurrence:
            self.recur_proj = nn.Linear(2 * config.d_model, config.d_model, bias=False)
        self.norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        if config.tie_embeddings:
            self.lm_head.weight = self.embedding.weight
        # Each future offset gets an independent adapter and shares the vocabulary matrix.
        self.mtp = nn.ModuleList(
            nn.Sequential(nn.Linear(config.d_model, config.d_model, bias=False),
                          RMSNorm(config.d_model, eps=config.norm_eps))
            for _ in range(config.mtp.num_heads if config.mtp.enabled else 0)
        )
        self._initialize()

    def _initialize(self):
        std = self.config.init_std
        residual_std = std / (2 * self.config.effective_layers())**0.5 if self.config.scale_residual else std
        residual = {layer.mixer.out for layer in self.layers} | {layer.mlp.down for layer in self.layers}
        nn.init.normal_(self.embedding.weight, std=std)
        for module in self.modules():
            if isinstance(module, nn.Linear) and module.weight is not self.embedding.weight:
                nn.init.normal_(module.weight, std=residual_std if module in residual else std)

    def parameter_count(self):
        return sum(p.numel() for p in self.parameters())

    def forward(self, input_ids: Tensor, labels: Tensor | None = None, *,
                cache: ModelCache | None = None, use_cache=False, return_mtp=False,
                num_iterations=None, checkpoint_core=False) -> ModelOutput:
        """Pass unshifted labels (usually input_ids). Cache is for contiguous inference chunks."""
        offset = cache.length if cache else 0
        if input_ids.ndim != 2 or not input_ids.size(1):
            raise ValueError("Expected nonempty [batch, time] input_ids")
        length = offset + input_ids.size(1)
        if length > self.config.max_seq_len:
            raise ValueError("Sequence exceeds max_seq_len")
        if cache is not None:
            use_cache = True
        if labels is not None and (use_cache or labels.shape != input_ids.shape or length < 2):
            raise ValueError("Training requires matching unshifted labels, >=2 tokens and no cache")

        x, states, count = run_decoder(
            self, self.embedding(input_ids), cache, use_cache, num_iterations,
            torch.cat, checkpoint if checkpoint_core and self.training and not use_cache else None,
        )
        x = self.norm(x)
        logits = self.lm_head(x)
        loss = prediction_loss(logits, labels, 1) if labels is not None else None
        drafts, auxiliary = [], []
        if labels is not None or return_mtp:
            for distance, head in enumerate(self.mtp, start=2):
                if distance >= length and not return_mtp:
                    break
                scores = self.lm_head(head(x))
                if return_mtp:
                    drafts.append(scores)
                if labels is not None and distance < length:
                    auxiliary.append(prediction_loss(scores, labels, distance))
        if auxiliary:
            loss = loss + self.config.mtp.loss_weight * torch.stack(auxiliary).mean()
        return ModelOutput(logits, loss, tuple(drafts),
                           ModelCache(length, states, count) if use_cache else None)
