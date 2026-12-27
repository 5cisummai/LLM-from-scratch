"""Shared layer scheduling for PyTorch and MLX."""
EFFORTS = {"instant": 1, "minimal": 1, "low": 2, "medium": 3, "high": 4, "max": 5}


def run_decoder(model, x, cache, use_cache, num_iterations, concatenate, checkpoint=None):
    config = model.config
    r = config.recurrence
    offset = cache.length if cache else 0
    if cache and num_iterations is None:
        num_iterations = cache.num_iterations
    count = config.iterations(num_iterations)
    if cache and count != cache.num_iterations:
        raise ValueError("Cannot change effort with a populated cache")

    # Allocate one temporal slot per execution, except for reused attention.
    states = []
    shared = {}

    def run(i, x, core=False):
        reuse = core and r.share_kv and config.layer_pattern[i % len(config.layer_pattern)] == "attention"
        kv = shared.get(i)
        if cache and kv is None and len(states) >= len(cache.layers):
            raise ValueError("Cache layer count mismatch")
        previous = cache.layers[len(states)] if cache and kv is None else None
        args = (x, previous, offset, use_cache or reuse, kv)
        layer = model.layers[i]
        if core and checkpoint is not None:
            x, state = checkpoint(layer, *args, use_reentrant=False)
        else:
            x, state = layer(*args)
        if kv is None:
            if reuse:
                shared[i] = state
            if use_cache:
                states.append(state)
        return x

    p = r.prelude_layers if r else config.n_layers
    for i in range(p):
        x = run(i, x)
    if r:
        anchor = x
        end = p + r.core_layers
        for _ in range(count):
            x = model.recur_proj(concatenate((x, anchor), -1))
            for i in range(p, end):
                x = run(i, x, core=True)
        for i in range(end, config.n_layers):
            x = run(i, x)
    if cache and len(states) != len(cache.layers):
        raise ValueError("Cache layer count mismatch")
    return x, tuple(states), count
