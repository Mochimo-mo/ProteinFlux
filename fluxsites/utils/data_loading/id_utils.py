import logging
import pandas as pd
from typing import Any, Optional, Set

logger = logging.getLogger(__name__)


def _sanitize_ptm_type(raw_value: Any, target_ptm_type: str, override_cache: Optional[Set[str]] = None, context: str = "") -> str:
    """Normalize ptm_type values to avoid leaking label information."""
    canonical_value = str(target_ptm_type).strip()
    normalized_target = canonical_value.lower()

    if raw_value is None:
        raw_str = ""
    else:
        raw_str = str(raw_value).strip()

    raw_lower = raw_str.lower()
    if raw_lower and raw_lower != normalized_target:
        reason = " PTM "
        if raw_lower.startswith("non_") and raw_lower.endswith(normalized_target):
            reason = " PTM "
        cache_key = f"{context}:{raw_lower}" if context else raw_lower
        if override_cache is not None and cache_key not in override_cache:
            logger.warning(
                "DataLoadingOptimizer: Samples ptm_type='%s' '%s' (%s)",
                raw_str,
                canonical_value,
                reason,
            )
            override_cache.add(cache_key)
        return canonical_value

    return canonical_value


def _normalize_uniprot_id(value: Any) -> Optional[str]:
    """Normalize a raw UniProt ID to a valid string; return None for invalid values."""
    if value is None:
        return None

    # Handle missing values/NaN
    try:
        if pd.isna(value):  # type: ignore[arg-type]
            return None
    except TypeError:
        # Some custom objects do not support pd.isna; ignore this error.
        pass

    # Convert to string and strip surrounding whitespace.
    normalized = str(value).strip()
    if not normalized:
        return None

    lower = normalized.lower()
    if lower in {"nan", "none", "null"}:
        return None

    return normalized


def normalize_uniprot_id(value: Any) -> Optional[str]:
    """Public API wrapping the internal UniProt ID normalization logic."""
    return _normalize_uniprot_id(value)
