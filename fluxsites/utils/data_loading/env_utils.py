import os
import logging


LMDB_CACHE_FILENAME = "protein_features.lmdb"
DEFAULT_LMDB_MAP_SIZE_BYTES = 8 * 1024 * 1024 * 1024  # 8 GB default capacity


def _resolve_lmdb_map_size() -> int:
    """Resolve LMDB map size from environment variables with sane fallback."""

    env_value = os.environ.get("PTM_LMDB_MAP_SIZE")
    if env_value:
        try:
            map_size = int(env_value)
            if map_size > 0:
                return map_size
            logger.warning("PTM_LMDB_MAP_SIZE, %s ", env_value)
        except ValueError:
            logger.warning(" PTM_LMDB_MAP_SIZE='%s', Use ", env_value)
    return DEFAULT_LMDB_MAP_SIZE_BYTES

logger = logging.getLogger(__name__)


def _parse_env_bool(key: str, default: bool) -> bool:
    raw = os.environ.get(key)
    if raw is None:
        return default
    normalized = raw.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    return default


def _parse_env_int(key: str, default: int, minimum: int = 1) -> int:
    raw = os.environ.get(key)
    if raw is None:
        return default
    try:
        value = int(raw)
        return max(value, minimum)
    except ValueError:
        logger.warning(" %s='%s', Use %s", key, raw, default)
        return default


def _parse_env_float(key: str, default: float, minimum: float = 0.0) -> float:
    raw = os.environ.get(key)
    if raw is None:
        return default
    try:
        value = float(raw)
        if minimum is not None:
            value = max(value, minimum)
        return value
    except ValueError:
        logger.warning(" %s='%s', Use %.3f", key, raw, default)
        return default
