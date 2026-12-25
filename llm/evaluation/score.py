"""Score text continuations with an MLX language model."""
import math

import mlx.core as mx


def encode_pair(tokenizer, context, continuation):
    context_ids = tokenizer.encode(context, bos=True, eos=False)
    whole_ids = tokenizer.encode(context + continuation, bos=True, eos=False)
    if whole_ids[:len(context_ids)] == context_ids and len(whole_ids) > len(context_ids):
        return whole_ids, len(context_ids)
    continuation_ids = tokenizer.encode(continuation, bos=False, eos=False)
    if not continuation_ids:
        raise ValueError("Continuation must contain at least one token.")
    return context_ids + continuation_ids, len(context_ids)


def fit_context(ids, continuation_start, max_seq_len, bos_id):
    if len(ids) <= max_seq_len:
        return ids, continuation_start
    overflow = len(ids) - max_seq_len
    if continuation_start - overflow < 1:
        raise ValueError("Continuation exceeds the model context limit.")
    if ids and ids[0] == bos_id:
        trimmed = [bos_id] + ids[1 + overflow:]
        return trimmed, continuation_start - overflow
    return ids[overflow:], continuation_start - overflow


def loglikelihood(model, tokenizer, context, continuation):
    ids, start = encode_pair(tokenizer, context, continuation)
    ids, start = fit_context(ids, start, model.config.max_seq_len, tokenizer.bos_id)
    logits, _ = model(mx.array([ids]))
    scores = logits[0, start - 1:len(ids) - 1].astype(mx.float32)
    logprobs = scores - mx.logsumexp(scores, axis=-1, keepdims=True)
    targets = mx.array(ids[start:])
    token_logprobs = mx.take_along_axis(logprobs, targets[:, None], axis=-1)[:, 0]
    greedy = mx.argmax(scores, axis=-1)
    mx.eval(token_logprobs, greedy)
    total = float(token_logprobs.sum().item())
    is_greedy = bool(mx.all(greedy == targets).item())
    return total, is_greedy, len(ids) - start


def perplexity(total_logprob, tokens):
    if tokens < 1:
        raise ValueError("Perplexity needs at least one scored token.")
    return math.exp(-total_logprob / tokens)
