"""MLX reference implementation of the hybrid attention and DeltaNet model."""
from dataclasses import dataclass

from llm.model.recurrence import run_decoder

import mlx.core as mx
import mlx.nn as nn


@dataclass(frozen=True)
class AttentionState:
    keys: mx.array
    values: mx.array


@dataclass(frozen=True)
class DeltaState:
    memory: mx.array
    history: mx.array


@dataclass(frozen=True)
class ModelCache:
    length: int
    layers: tuple
    num_iterations: int = 1


class RMSNorm(nn.Module):
    def __init__(self, dims, eps):
        super().__init__()
        self.eps = eps
        self.weight = mx.ones((dims,))

    def __call__(self, x):
        return mx.fast.rms_norm(x, self.weight, self.eps)


class Rotary(nn.Module):
    def __init__(self, dim, theta):
        super().__init__()
        self.dim = dim
        self.theta = theta

    def __call__(self, q, k, offset):
        freq = mx.arange(0, self.dim, 2).astype(mx.float32) / self.dim
        positions = mx.arange(offset, offset + q.shape[1])
        angles = positions[:, None] * self.theta ** (-freq)
        cos, sin = mx.cos(angles)[:, None], mx.sin(angles)[:, None]

        def rotate(x):
            a, b = mx.split(x.astype(mx.float32), 2, axis=-1)
            rotated = mx.concatenate((a * cos - b * sin, b * cos + a * sin), axis=-1)
            return rotated.astype(x.dtype)

        return rotate(q), rotate(k) if k is not None else None


class CausalConv(nn.Module):
    def __init__(self, channels, kernel_size):
        super().__init__()
        self.keep = kernel_size - 1
        self.conv = nn.Conv1d(channels, channels, kernel_size, groups=channels, bias=False)

    def __call__(self, x, history, use_cache):
        if history is None:
            x = mx.pad(x, ((0, 0), (self.keep, 0), (0, 0)))
        else:
            x = mx.concatenate((history, x), axis=1)
        tail = x[:, x.shape[1] - self.keep:] if use_cache else None
        return nn.silu(self.conv(x)), tail


class GatedGQA(nn.Module):
    def __init__(self, config):
        super().__init__()
        attention = config.attention
        self.heads = attention.n_heads
        self.kv_heads = attention.n_kv_heads
        self.dim = attention.head_dim
        width = self.heads * self.dim
        kv = self.kv_heads * self.dim
        self.sizes = (width, kv, kv)
        self.qkv = nn.Linear(config.d_model, sum(self.sizes), bias=False)
        self.gate = nn.Linear(config.d_model, width, bias=False) if attention.output_gate else None
        self.out = nn.Linear(width, config.d_model, bias=False)
        self.q_norm = RMSNorm(self.dim, config.norm_eps) if attention.qk_norm else None
        self.k_norm = RMSNorm(self.dim, config.norm_eps) if attention.qk_norm else None
        self.rope = Rotary(self.dim, config.rope_theta) if attention.position_encoding == "rope" else None

    def __call__(self, x, state, offset, use_cache, shared_kv=None):
        batch, length, _ = x.shape
        if shared_kv is None:
            q, k, v = mx.split(self.qkv(x), (self.sizes[0], self.sizes[0] + self.sizes[1]), axis=-1)
            q = q.reshape(batch, length, self.heads, self.dim)
            k = k.reshape(batch, length, self.kv_heads, self.dim)
            v = v.reshape(batch, length, self.kv_heads, self.dim)
            if self.q_norm is not None:
                q, k = self.q_norm(q), self.k_norm(k)
            if self.rope is not None:
                q, k = self.rope(q, k, offset)
            q, k, v = (tensor.transpose(0, 2, 1, 3) for tensor in (q, k, v))
            if state is not None:
                k = mx.concatenate((state.keys, k), axis=2)
                v = mx.concatenate((state.values, v), axis=2)
        else:
            q = (x @ self.qkv.weight[:self.sizes[0]].T).reshape(batch, length, self.heads, self.dim)
            if self.q_norm is not None:
                q = self.q_norm(q)
            if self.rope is not None:
                q, _ = self.rope(q, None, offset)
            q = q.transpose(0, 2, 1, 3)
            k, v = shared_kv.keys, shared_kv.values
        mask = None
        if offset and length > 1:
            positions = mx.arange(k.shape[2])
            mask = positions[None, :] <= positions[offset:, None]
        cache = AttentionState(k, v) if use_cache and shared_kv is None else None
        y = mx.fast.scaled_dot_product_attention(
            q, k, v, scale=self.dim ** -0.5,
            mask="causal" if offset == 0 else mask,
        )
        y = y.transpose(0, 2, 1, 3).reshape(batch, length, -1)
        if self.gate is not None:
            y = y * mx.sigmoid(self.gate(x))
        return self.out(y), cache


def delta_rule(q, k, v, g, beta, initial_state=None):
    batch, length, heads, dim = q.shape
    memory = initial_state
    if memory is None:
        memory = mx.zeros((batch, heads, dim, v.shape[-1]), dtype=mx.float32)
    outputs = []
    scale = dim ** -0.5
    for t in range(length):
        key = k[:, t].astype(mx.float32)[:, :, None, :]
        query = q[:, t].astype(mx.float32)[:, :, None, :] * scale
        memory = memory * mx.exp(g[:, t].astype(mx.float32))[:, :, None, None]
        error = v[:, t].astype(mx.float32) - (key @ memory).squeeze(-2)
        update = error * beta[:, t].astype(mx.float32)[:, :, None]
        memory = memory + key.transpose(0, 1, 3, 2) * update[:, :, None, :]
        outputs.append((query @ memory).squeeze(-2))
    return mx.stack(outputs, axis=1).astype(v.dtype), memory


class GatedDeltaNet(nn.Module):
    def __init__(self, config):
        super().__init__()
        delta = config.delta_net
        self.heads = delta.n_heads
        width = delta.head_dim * delta.n_heads
        values = delta.value_dim * delta.n_heads
        self.sizes = (width, width, values)
        self.qkv = nn.Linear(config.d_model, sum(self.sizes), bias=False)
        self.conv = CausalConv(sum(self.sizes), delta.conv_kernel_size)
        self.controls = nn.Linear(config.d_model, 2 * delta.n_heads, bias=False)
        self.log_rate = mx.zeros((delta.n_heads,))
        self.step_bias = mx.zeros((delta.n_heads,))
        self.rope = Rotary(delta.head_dim, config.rope_theta) if delta.position_encoding == "rope" else None
        self.norm = RMSNorm(delta.value_dim, config.norm_eps)
        self.gate = nn.Linear(config.d_model, values, bias=False) if delta.output_gate else None
        self.out = nn.Linear(values, config.d_model, bias=False)

    def __call__(self, x, state, offset, use_cache):
        history = None if state is None else state.history
        memory = None if state is None else state.memory
        mixed, tail = self.conv(self.qkv(x), history, use_cache)
        batch, length, _ = mixed.shape
        q, k, v = mx.split(mixed, (self.sizes[0], self.sizes[0] + self.sizes[1]), axis=-1)
        q = q.reshape(batch, length, self.heads, -1)
        k = k.reshape(batch, length, self.heads, -1)
        v = v.reshape(batch, length, self.heads, -1)
        q, k = (normalize(tensor).astype(v.dtype) for tensor in (q, k))
        if self.rope is not None:
            q, k = self.rope(q, k, offset)
        step, write = mx.split(self.controls(x).astype(mx.float32), 2, axis=-1)
        g = -mx.exp(self.log_rate.astype(mx.float32)) * nn.softplus(step + self.step_bias.astype(mx.float32))
        beta = mx.sigmoid(write)
        y, memory = delta_rule(q, k, v, g, beta, memory)
        y = self.norm(y).reshape(batch, length, -1)
        if self.gate is not None:
            y = y * nn.silu(self.gate(x))
        cache = DeltaState(memory, tail) if use_cache else None
        return self.out(y), cache


class SwiGLU(nn.Module):
    def __init__(self, width, hidden):
        super().__init__()
        self.up_gate = nn.Linear(width, 2 * hidden, bias=False)
        self.down = nn.Linear(hidden, width, bias=False)

    def __call__(self, x):
        up, gate = mx.split(self.up_gate(x), 2, axis=-1)
        return self.down(up * nn.silu(gate))


class DecoderBlock(nn.Module):
    def __init__(self, config, kind):
        super().__init__()
        self.mixer_norm = RMSNorm(config.d_model, config.norm_eps)
        self.mixer = GatedGQA(config) if kind == "attention" else GatedDeltaNet(config)
        self.mlp_norm = RMSNorm(config.d_model, config.norm_eps)
        self.mlp = SwiGLU(config.d_model, config.d_ff)

    def __call__(self, x, state, offset, use_cache, shared_kv=None):
        args = (self.mixer_norm(x), state, offset, use_cache)
        if shared_kv is None:
            mixed, cache = self.mixer(*args)
        else:
            mixed, cache = self.mixer(*args, shared_kv=shared_kv)
        x = x + mixed
        return x + self.mlp(self.mlp_norm(x)), cache


class LanguageModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(config.vocab_size, config.d_model)
        pattern = config.layer_pattern
        self.layers = [DecoderBlock(config, pattern[i % len(pattern)]) for i in range(config.n_layers)]
        if config.recurrence:
            self.recur_proj = nn.Linear(2 * config.d_model, config.d_model, bias=False)
        self.norm = RMSNorm(config.d_model, config.norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

    def __call__(self, input_ids, cache=None, use_cache=False, num_iterations=None):
        offset = 0 if cache is None else cache.length
        if input_ids.ndim != 2 or input_ids.shape[1] == 0:
            raise ValueError("Expected nonempty [batch, time] input_ids")
        length = offset + input_ids.shape[1]
        if length > self.config.max_seq_len:
            raise ValueError("Sequence exceeds max_seq_len")
        if cache is not None:
            use_cache = True
        x, states, count = run_decoder(
            self, self.embedding(input_ids), cache, use_cache, num_iterations,
            mx.concatenate,
        )
        logits = self.lm_head(self.norm(x))
        next_cache = ModelCache(length, states, count) if use_cache else None
        return logits, next_cache


def normalize(x, eps=1e-12):
    values = x.astype(mx.float32)
    return values / mx.maximum(mx.linalg.norm(values, axis=-1, keepdims=True), eps)
