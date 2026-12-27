"""Sample tokens from an MLX model."""
import math

import mlx.core as mx


def generate(model, tokenizer, prompt, *, max_tokens=64, temperature=0.8, top_k=50, top_p=0.95,
             repetition_penalty=1.0, num_iterations=None):
    if not isinstance(prompt, str) or len(prompt) > 20000:
        raise ValueError("Prompt must be text with at most 20,000 characters.")
    if not (1 <= max_tokens <= 256 and math.isfinite(temperature) and 0 <= temperature <= 2
            and 0 <= top_k <= model.config.vocab_size and math.isfinite(top_p) and 0 < top_p <= 1
            and math.isfinite(repetition_penalty) and 1 <= repetition_penalty <= 2):
        raise ValueError("Invalid sampling settings.")
    ids = tokenizer.encode(prompt, bos=True, eos=False)
    if len(ids) + max_tokens > model.config.max_seq_len:
        raise ValueError("Prompt plus requested output exceeds the model context limit.")
    tokens = mx.array([ids])
    cache = None
    generated = []
    for _ in range(max_tokens):
        logits, cache = model(tokens, cache=cache, use_cache=True, num_iterations=num_iterations)
        token = sample(logits[0, -1], temperature, top_k, top_p, ids + generated, repetition_penalty)
        if token == tokenizer.eos_id:
            break
        generated.append(token)
        tokens = mx.array([[token]])
    return tokenizer.decode(ids[1:] + generated), len(generated)


def apply_repetition_penalty(logits, token_ids, penalty):
    if penalty == 1 or not token_ids:
        return logits
    seen = mx.array(sorted(set(token_ids)))
    selected = logits[seen]
    logits[seen] = mx.where(selected < 0, selected * penalty, selected / penalty)
    return logits


def sample(logits, temperature, top_k, top_p, token_ids=(), repetition_penalty=1.0):
    logits = mx.array(logits.astype(mx.float32))
    logits = apply_repetition_penalty(logits, token_ids, repetition_penalty)
    if temperature == 0:
        return int(mx.argmax(logits).item())
    logits = logits / temperature
    if top_k:
        threshold = mx.sort(logits)[-top_k]
        logits = mx.where(logits < threshold, -mx.inf, logits)
    if top_p < 1:
        order = mx.argsort(-logits)
        sorted_logits = logits[order]
        probabilities = mx.softmax(sorted_logits)
        remove = mx.cumsum(probabilities) - probabilities >= top_p
        sorted_logits = mx.where(remove, -mx.inf, sorted_logits)
        logits = mx.zeros_like(logits)
        logits[order] = sorted_logits
    return int(mx.random.categorical(logits).item())
