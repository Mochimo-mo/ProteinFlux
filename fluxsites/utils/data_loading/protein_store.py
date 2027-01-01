import atexit
import logging
import threading
from collections import OrderedDict
from typing import Any, Dict, Iterable, Optional

import h5py
import numpy as np

from utils.data_loading.env_utils import _parse_env_int
from utils.data_loading.structure_utils import load_sequence_from_fasta
from utils.data_loading.lazy_entry import LazyProteinEntry

logger = logging.getLogger(__name__)


class LazyProteinFeatureStore:
    """Lightweight store for on-demand protein feature access, compatible with multi-process loading."""

    def __init__(
        self,
        features_path: str,
        *,
        lazy_loading: bool = True,
        h5_cache_bytes: int = 512 * 1024 * 1024,
        h5_cache_slots: int = 1_048_575,
        h5_cache_w0: float = 0.75,
        known_proteins: Optional[Iterable[str]] = None,
        structure_map: Optional[Dict[str, bool]] = None,
        sequence_lengths: Optional[Dict[str, int]] = None,
        max_lazy_cache_entries: Optional[int] = None,
        fasta_dir: Optional[str] = None,
        pdb_dir: Optional[str] = None,
        micro_env_cache: Optional[Dict[str, np.ndarray]] = None,
    ) -> None:
        self.features_path = str(features_path)
        self.lazy_loading = bool(lazy_loading)
        self._h5_cache_bytes = int(h5_cache_bytes)
        self._h5_cache_slots = int(h5_cache_slots)
        self._h5_cache_w0 = float(h5_cache_w0)
        self._known_proteins = set(known_proteins) if known_proteins is not None else None
        self._structure_map = dict(structure_map) if structure_map else {}
        self._sequence_lengths = dict(sequence_lengths) if sequence_lengths else {}
        self.fasta_dir = fasta_dir
        self.pdb_dir = pdb_dir
        self._micro_env_cache_external = micro_env_cache or {}
        self._h5_file: Optional[h5py.File] = None
        self._proteins_group: Optional[h5py.Group] = None
        if max_lazy_cache_entries is None:
            max_lazy_cache_entries = _parse_env_int("PTM_LAZY_CACHE_MAX_ENTRIES", 512, minimum=32)
        self._max_lazy_cache_entries: Optional[int] = int(max_lazy_cache_entries) if max_lazy_cache_entries else None
        self._lazy_cache: "OrderedDict[str, LazyProteinEntry]" = OrderedDict()
        self._eager_cache: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.Lock()
        atexit.register(self.close)

    def _get_h5_file(self, mode: str = "r") -> h5py.File:
        # Check if we need to reopen (either file is None, or mode mismatch)
        need_reopen = self._h5_file is None
        if not need_reopen:
            # If current mode is 'r' but we need 'r+', we must reopen
            if mode == "r+" and self._h5_file.mode == "r":
                need_reopen = True
        
        if need_reopen:
            if self._h5_file is not None:
                try:
                    # CRITICAL: Clear stale LazyProteinEntry references when closing file
                    for entry in self._lazy_cache.values():
                        try:
                            if isinstance(entry, LazyProteinEntry):
                                entry.close()
                        except Exception:
                            pass
                    self._lazy_cache.clear()

                    self._h5_file.close()
                except Exception:
                    pass
                self._h5_file = None
                # CRITICAL: Invalidate the group cache when file is closed
                self._proteins_group = None
            
            try:
                self._h5_file = h5py.File(
                    self.features_path,
                    mode,
                    rdcc_nbytes=self._h5_cache_bytes,
                    rdcc_nslots=self._h5_cache_slots,
                    rdcc_w0=self._h5_cache_w0,
                )
            except Exception as exc:  # pragma: no cover - rare hardware/IO exception
                # Ensure state is clean on failure
                self._h5_file = None
                self._proteins_group = None
                raise RuntimeError(f" {self.features_path} (mode={mode}): {exc}") from exc
        return self._h5_file

    def _get_proteins_group(self, mode: str = "r") -> "h5py.Group":
        # Check conditions to refresh group:
        # 1. Group is None
        # 2. File is None (should imply 1, but safety first)
        # 3. Mode upgrade needed (r -> r+)
        refresh = (self._proteins_group is None) or (self._h5_file is None)
        
        if not refresh and mode == "r+" and self._h5_file is not None:
             if hasattr(self._h5_file, 'mode') and self._h5_file.mode == "r":
                 refresh = True

        if refresh:
            h5_file = self._get_h5_file(mode)
            if "proteins" not in h5_file:
                if mode == "r+":
                    self._proteins_group = h5_file.create_group("proteins")
                else:
                    raise KeyError(f" {self.features_path} 'proteins' ")
            else:
                self._proteins_group = h5_file["proteins"]
        return self._proteins_group

    def _get_protein_group(self, protein_id: str) -> Optional["h5py.Group"]:
        group = self._get_proteins_group()
        if protein_id not in group:
            return None
        return group[protein_id]

    def _prune_lazy_cache(self) -> None:
        if self._max_lazy_cache_entries is None:
            return
        while len(self._lazy_cache) > self._max_lazy_cache_entries:
            old_pid, old_entry = self._lazy_cache.popitem(last=False)
            try:
                if isinstance(old_entry, LazyProteinEntry):
                    old_entry.close()
            except Exception as exc:  # pragma: no cover - defensive cleanup
                logger.debug(" LoadProtein %s: %s", old_pid, exc)

    def has_protein(self, protein_id: str) -> bool:
        if self._known_proteins is not None:
            return protein_id in self._known_proteins
        group = self._get_proteins_group()
        return protein_id in group

    def register_known_proteins(self, protein_ids: Iterable[str]) -> None:
        if protein_ids is None:
            return
        if self._known_proteins is None:
            self._known_proteins = set()
        self._known_proteins.update(str(pid) for pid in protein_ids)

    def has_structure(self, protein_id: str) -> bool:
        if protein_id in self._structure_map:
            return bool(self._structure_map[protein_id])
        protein_group = self._get_protein_group(protein_id)
        if protein_group is None:
            self._structure_map[protein_id] = False
            return False
        has_struct = "structure_features" in protein_group
        self._structure_map[protein_id] = has_struct
        return has_struct

    def get_sequence_length(self, protein_id: str) -> Optional[int]:
        if protein_id in self._sequence_lengths:
            return self._sequence_lengths[protein_id]
        protein_group = self._get_protein_group(protein_id)
        if protein_group is None:
            return None
        seq_dataset = protein_group.get("sequence_features")
        if seq_dataset is None:
            return None
        seq_len = int(seq_dataset.shape[0])
        self._sequence_lengths[protein_id] = seq_len
        return seq_len

    def get_entry(self, protein_id: str) -> Optional[Any]:
        if self.lazy_loading:
            entry = self._lazy_cache.get(protein_id)
            if entry is not None:
                self._lazy_cache.move_to_end(protein_id)
                return entry

            with self._lock:
                entry = self._lazy_cache.get(protein_id)
                if entry is None:
                    protein_group = self._get_protein_group(protein_id)
                    if protein_group is None:
                        return None
                
                    if "sequence_features" not in protein_group:
                        return None
                    
                    entry = LazyProteinEntry(protein_id, protein_group, fasta_dir=self.fasta_dir, pdb_dir=self.pdb_dir)
                    
                    # Inject precomputed micro-environment features.
                    if protein_id in self._micro_env_cache_external:
                        entry.micro_env_features = self._micro_env_cache_external[protein_id]
                        
                    self._lazy_cache[protein_id] = entry
                    self._lazy_cache.move_to_end(protein_id)
                    self._prune_lazy_cache()
                else:
                    self._lazy_cache.move_to_end(protein_id)
                return entry

        entry = self._eager_cache.get(protein_id)
        if entry is not None:
            return entry

        with self._lock:
            entry = self._eager_cache.get(protein_id)
            if entry is None:
                protein_group = self._get_protein_group(protein_id)
                if protein_group is None:
                    return None
                
                if "sequence_features" not in protein_group:
                    return None
                    
                entry = {
                    "sequence_features": protein_group["sequence_features"][()],
                    "sequence_cls": protein_group["sequence_cls"][()],
                    "sequence_mean": protein_group["sequence_mean"][()],
                }
                
                # Try to load sequence string
                try:
                    seq_bytes = protein_group.attrs.get("sequence")
                    if isinstance(seq_bytes, bytes):
                        entry["sequence_str"] = seq_bytes.decode('utf-8')
                    else:
                        entry["sequence_str"] = str(seq_bytes) if seq_bytes is not None else None
                except Exception:
                    entry["sequence_str"] = None

                if not entry["sequence_str"] and self.fasta_dir:
                    entry["sequence_str"] = load_sequence_from_fasta(protein_id, self.fasta_dir)

                if "structure_features" in protein_group:
                    entry.update(
                        {
                            "structure_features": protein_group["structure_features"][()],
                            "structure_cls": protein_group["structure_cls"][()],
                            "structure_mean": protein_group["structure_mean"][()],
                        }
                    )
                    self._structure_map.setdefault(protein_id, True)
                else:
                    entry.update(
                        {
                            "structure_features": None,
                            "structure_cls": None,
                            "structure_mean": None,
                        }
                    )
                    self._structure_map.setdefault(protein_id, False)
                
                # Inject precomputed micro-environment features.
                if protein_id in self._micro_env_cache_external:
                    entry["micro_env_features"] = self._micro_env_cache_external[protein_id]
                else:
                    entry["micro_env_features"] = None
            
        self._eager_cache[protein_id] = entry
        return entry

    def save_micro_environment_to_h5(self, micro_env_dict: Dict[str, np.ndarray]) -> None:
        """Persist micro-environment features into the HDF5 file.

        Intentionally disabled to avoid HDF5 file-locking issues; features are
        kept in the in-memory cache instead (see ``save_micro_environment_features``).
        """
        return

    def save_micro_environment_features(self, micro_env_dict: Dict[str, np.ndarray], cache_dir: str = None) -> None:
        """
        Save micro-environment features into LMDB (if available) and/or HDF5.
        """
        if not micro_env_dict:
            return

        # 1. Update in-memory cache
        for pid, feat in micro_env_dict.items():
             self.update_micro_env_cache(pid, feat)

        # 2. Save to HDF5 (Persistent storage)
        self.save_micro_environment_to_h5(micro_env_dict)

    def update_micro_env_cache(self, protein_id: str, features: np.ndarray) -> None:
        """Update the in-memory micro-environment cache."""
        if features is None:
            return
        self._micro_env_cache_external[protein_id] = features
        
        # Try to update active lazy entry if exists
        if self.lazy_loading:
            if protein_id in self._lazy_cache:
                entry = self._lazy_cache[protein_id]
                if isinstance(entry, LazyProteinEntry):
                    entry.micro_env_features = features
        else:
            if protein_id in self._eager_cache:
                entry = self._eager_cache[protein_id]
                if isinstance(entry, dict):
                    entry["micro_env_features"] = features

    def close(self) -> None:
        if self._h5_file is not None:
            try:
                self._h5_file.close()
            except Exception as exc:  # pragma: no cover - rare IO exception
                logger.warning(": %s", exc)
            finally:
                self._h5_file = None
                self._proteins_group = None
                for entry in self._lazy_cache.values():
                    try:
                        if isinstance(entry, LazyProteinEntry):
                            entry.close()
                    except Exception as exc:  # pragma: no cover - defensive cleanup
                        logger.debug(" Load: %s", exc)
                self._lazy_cache.clear()
                self._eager_cache.clear()

    def __del__(self) -> None:  # pragma: no cover - destructor is inherently unpredictable
        try:
            self.close()
        except Exception:
            pass

    def __getstate__(self) -> Dict[str, Any]:
        state = dict(self.__dict__)
        state['_h5_file'] = None
        state['_proteins_group'] = None
        state['_lazy_cache'] = OrderedDict()
        state['_lock'] = None
        return state

    def __setstate__(self, state: Dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._lazy_cache = OrderedDict()
        self._lock = threading.Lock()
        atexit.register(self.close)
