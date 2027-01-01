import math


def _resolve_branch_hidden_dim(config: dict) -> int:
    branch_dim = config.get('branch_hidden_dim')
    if branch_dim is None:
        branch_dim = config.get('fusion_hidden_dim')
    if branch_dim is None:
        branch_dim = 256
    return max(1, int(branch_dim))


def _positive_int(config: dict, key: str, default: int) -> int:
    value = config.get(key, default)
    try:
        value_int = int(value)
    except (TypeError, ValueError):
        return default
    return max(1, value_int)


def _collect_divisors(value: int) -> list:
    divisors = set()
    upper = int(math.sqrt(value)) + 1
    for candidate in range(1, upper):
        if value % candidate == 0:
            divisors.add(candidate)
            divisors.add(value // candidate)
    return sorted(divisors)


def adjust_cross_attention_hyperparams(config: dict) -> None:
    """Adjust cross-attention head count and contrastive projection dim for stability."""
    branch_dim = _resolve_branch_hidden_dim(config)
    config['branch_hidden_dim'] = branch_dim

    min_heads = _positive_int(config, 'cross_attention_min_heads', 4)
    max_heads = max(min_heads, _positive_int(config, 'cross_attention_max_heads', min_heads))

    min_per_head = _positive_int(config, 'cross_attention_min_per_head_dim', 32)
    max_per_head = max(min_per_head, _positive_int(config, 'cross_attention_max_per_head_dim', 96))
    target_per_head = int(config.get('cross_attention_target_per_head_dim', 64))
    target_per_head = max(min_per_head, min(max_per_head, target_per_head))

    divisors = _collect_divisors(branch_dim)
    head_candidates = [
        (heads, branch_dim // heads)
        for heads in divisors
        if min_heads <= heads <= max_heads and branch_dim % heads == 0
    ]

    preferred = None
    bounded_candidates = [candidate for candidate in head_candidates if min_per_head <= candidate[1] <= max_per_head]
    if bounded_candidates:
        preferred = min(bounded_candidates, key=lambda pair: abs(pair[1] - target_per_head))
    elif head_candidates:
        preferred = min(head_candidates, key=lambda pair: abs(pair[1] - target_per_head))
    else:
        fallback_heads = min(max_heads, divisors[-1]) if divisors else min_heads
        if fallback_heads < min_heads:
            fallback_heads = min_heads
        while branch_dim % fallback_heads != 0 and fallback_heads > 1:
            fallback_heads -= 1
        if branch_dim % fallback_heads != 0:
            fallback_heads = 1
        preferred = (fallback_heads, branch_dim // max(1, fallback_heads))

    heads, per_head_dim = preferred
    if heads < min_heads and branch_dim % min_heads == 0:
        heads = min_heads
        per_head_dim = branch_dim // heads
    config['cross_attention_heads'] = int(heads)
    config['cross_attention_per_head_dim'] = int(per_head_dim)

    ratio = float(config.get('contrastive_projection_ratio', 1.0))
    min_proj = max(per_head_dim, int(config.get('contrastive_projection_min', per_head_dim)))
    max_proj = int(config.get('contrastive_projection_max', max(branch_dim, min_proj)))
    round_to = _positive_int(config, 'contrastive_projection_round_to', 32)

    proposed = int(branch_dim * ratio)
    if proposed <= 0:
        proposed = branch_dim
    proposed = max(min_proj, proposed)
    proposed = min(max_proj, proposed)

    if round_to > 1:
        proposed = int(math.ceil(proposed / round_to) * round_to)
    proposed = min(max_proj, max(min_proj, proposed))

    config['contrastive_projection_dim'] = int(proposed)
    config['contrastive_projection_ratio_effective'] = proposed / max(1, branch_dim)
