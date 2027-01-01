"""Thin facade for the data loading API.

The implementation now lives in the :mod:`utils.data_loading` subpackage. This
module simply re-exports every name that was previously importable from
``utils.data_loading_optimizer`` so that existing import paths keep working.
"""

import logging

# Importing the package triggers the HDF5 file-locking side effect defined in
# ``utils/data_loading/__init__.py``.
import utils.data_loading  # noqa: F401

from utils.data_loading.env_utils import (
    LMDB_CACHE_FILENAME,
    DEFAULT_LMDB_MAP_SIZE_BYTES,
    _resolve_lmdb_map_size,
    _parse_env_bool,
    _parse_env_int,
    _parse_env_float,
)
from utils.data_loading.id_utils import (
    _sanitize_ptm_type,
    _normalize_uniprot_id,
    normalize_uniprot_id,
)
from utils.data_loading.structure_utils import (
    _extract_ca_coords_fast,
    load_sequence_from_fasta,
    _compute_micro_env_from_coords,
    _compute_single_protein_micro_env,
)
from utils.data_loading.lazy_entry import LazyProteinEntry
from utils.data_loading.optimizer import DataLoadingOptimizer
from utils.data_loading.protein_store import LazyProteinFeatureStore
from utils.data_loading.on_demand_dataset import OnDemandPTMDataset
from utils.data_loading.samplers import (
    StratifiedBatchSampler,
    RotatingBalancedSampler,
)
from utils.data_loading.pipeline import optimize_data_loading

logger = logging.getLogger(__name__)

__all__ = [
    "LMDB_CACHE_FILENAME",
    "DEFAULT_LMDB_MAP_SIZE_BYTES",
    "_resolve_lmdb_map_size",
    "_parse_env_bool",
    "_parse_env_int",
    "_parse_env_float",
    "_sanitize_ptm_type",
    "_normalize_uniprot_id",
    "normalize_uniprot_id",
    "_extract_ca_coords_fast",
    "load_sequence_from_fasta",
    "_compute_micro_env_from_coords",
    "_compute_single_protein_micro_env",
    "LazyProteinEntry",
    "DataLoadingOptimizer",
    "LazyProteinFeatureStore",
    "OnDemandPTMDataset",
    "StratifiedBatchSampler",
    "RotatingBalancedSampler",
    "optimize_data_loading",
    "logger",
]
