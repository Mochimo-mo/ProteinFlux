import os
import atexit
import logging
import pickle
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import cpu_count
from typing import Any, Dict, Generator, List, Optional, Set

import h5py
import numpy as np
import pandas as pd

try:
    import lmdb  # type: ignore
    _LMDB_AVAILABLE = True
except ImportError:  # pragma: no cover - optional dependency
    lmdb = None  # type: ignore
    _LMDB_AVAILABLE = False

try:
    from Bio import SeqIO
    import Bio.PDB as bpdb
except ImportError:
    SeqIO = None
    bpdb = None

from utils.common_utils import safe_pickle_load, safe_pickle_loads
from utils.data_loading.env_utils import (
    LMDB_CACHE_FILENAME,
    _resolve_lmdb_map_size,
    _parse_env_bool,
    _parse_env_int,
    _parse_env_float,
)
from utils.data_loading.id_utils import _sanitize_ptm_type
from utils.data_loading.structure_utils import _compute_single_protein_micro_env
from utils.data_loading.lazy_entry import LazyProteinEntry

logger = logging.getLogger(__name__)


class DataLoadingOptimizer:
    """Data loading optimizer."""
    
    def __init__(self, esm_features_path: str, num_workers: int = None, *, lazy_loading: Optional[bool] = None, fasta_dir: Optional[str] = None, pdb_dir: Optional[str] = None):
        """
        Initialize the data loading optimizer.
        
        Args:
            esm_features_path: Path to the ESM feature file.
            num_workers: Number of worker processes (defaults to CPU cores with an upper bound).
            fasta_dir: FASTA directory used to supplement missing sequences.
            pdb_dir: PDB directory used to compute micro-environment geometry features.
        """
        self.esm_features_path = esm_features_path
        self.num_workers = num_workers or min(cpu_count(), 8)  # Cap the maximum number of processes
        self.fasta_dir = fasta_dir
        self.pdb_dir = pdb_dir
        self._ptm_override_cache: Set[str] = set()
        self._missing_micro_env_warning_count = 0
        self._lmdb_map_size = _resolve_lmdb_map_size()
        self.lazy_loading = lazy_loading if lazy_loading is not None else _parse_env_bool("PTM_LAZY_LOADING", True)
        self._h5_cache_bytes = _parse_env_int("PTM_H5_CACHE_BYTES", 128 * 1024 * 1024, minimum=8 * 1024 * 1024)
        self._h5_cache_slots = _parse_env_int("PTM_H5_CACHE_SLOTS", 1_048_575, minimum=1024)
        self._h5_cache_w0 = _parse_env_float("PTM_H5_CACHE_W0", 0.75, minimum=0.01)
        self._h5_file: Optional[h5py.File] = None
        self._proteins_group: Optional[h5py.Group] = None
        self._lazy_cache: Dict[str, Any] = {}

        if self.lazy_loading:
            logger.info(
                " Load Enable, %s (HDF5 cache: %.2f MB, slots=%d)",
                self.esm_features_path,
                self._h5_cache_bytes / 1024 / 1024,
                self._h5_cache_slots,
            )
        else:
            logger.info(" Load Disable, Use Load ")

        atexit.register(self.close)
        
        logger.info(f"InitializeDataLoad,Use {self.num_workers} ")

    def _load_sequence_from_fasta(self, protein_id: str) -> Optional[str]:
        if not self.fasta_dir or not SeqIO:
            return None
        fasta_path = os.path.join(self.fasta_dir, f"{protein_id}.fasta")
        if not os.path.exists(fasta_path):
            return None
        try:
            record = SeqIO.read(fasta_path, "fasta")
            return str(record.seq)
        except Exception:
            return None

    @property
    def h5_cache_settings(self) -> Dict[str, float]:
        """Return current HDF5 cache settings for reuse by external lazy loaders."""
        return {
            "rdcc_nbytes": self._h5_cache_bytes,
            "rdcc_nslots": self._h5_cache_slots,
            "rdcc_w0": self._h5_cache_w0,
        }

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
                    # CRITICAL: When closing/reopening, all existing LazyProteinEntry objects 
                    # holding references to datasets in the old file handle become invalid.
                    # We must clear the cache to force reloading from the new handle.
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
                    self.esm_features_path,
                    mode,
                    rdcc_nbytes=self._h5_cache_bytes,
                    rdcc_nslots=self._h5_cache_slots,
                    rdcc_w0=self._h5_cache_w0,
                )
                logger.info(
                    " HDF5 (mode=%s),Use rdcc_nbytes=%.2f MB, rdcc_nslots=%d, rdcc_w0=%.2f",
                    mode,
                    self._h5_cache_bytes / 1024 / 1024,
                    self._h5_cache_slots,
                    self._h5_cache_w0,
                )
            except Exception as exc:
                # Ensure state is clean on failure
                self._h5_file = None
                self._proteins_group = None
                raise RuntimeError(f" {self.esm_features_path} (mode={mode}): {exc}") from exc
                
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
                    raise KeyError(f" {self.esm_features_path} 'proteins' ")
            else:
                self._proteins_group = h5_file["proteins"]
        return self._proteins_group

    def close(self) -> None:
        if self._h5_file is not None:
            try:
                self._h5_file.close()
            except Exception as exc:
                logger.warning(": %s", exc)
            finally:
                self._h5_file = None
                self._proteins_group = None
        
    def create_protein_index(self, output_path: str = None) -> Dict[str, Dict]:
        """
        Create a protein index for fast lookup.
        
        Args:
            output_path: Output path to save the index file.
            
        Returns:
            Dict: Protein index dictionary.
        """
        logger.info("CreateProtein.")
        
        protein_index = {}
        
        proteins_group = self._get_proteins_group()

        for protein_id in proteins_group.keys():
            protein_group = proteins_group[protein_id]

            # Record basic protein information.
            seq_features = protein_group['sequence_features']
            seq_len = seq_features.shape[0]
            seq_dim = seq_features.shape[1]

            protein_info = {
                'sequence_length': seq_len,
                'sequence_dim': seq_dim,
                'has_structure': 'structure_features' in protein_group
            }

            if protein_info['has_structure']:
                struct_features = protein_group['structure_features']
                protein_info['structure_dim'] = struct_features.shape[1]

            protein_index[protein_id] = protein_info
                
        logger.info(f"Create {len(protein_index)} Protein ")
        
        # Save index.
        if output_path:
            with open(output_path, 'wb') as f:
                pickle.dump(protein_index, f)
            logger.info(f"Protein Save: {output_path}")
            
        return protein_index
    
    def precompute_micro_environment(self, protein_ids: List[str], cache_dir: str = None, use_lmdb: bool = True, save_to_h5: bool = True) -> Dict[str, np.ndarray]:
        """Batch precompute micro-environment features for proteins."""
        if not self.pdb_dir:
            logger.warning(" pdb_dir,Skip ")
            return {}
            
        results = {}
        micro_env_cache_path = None
        lmdb_env = None
        
        # 0. Prefer loading from LMDB/Pickle (LMDB first).
        remaining_ids = list(protein_ids) # Start with all IDs
        lmdb_loaded_ids = set()
        
        if cache_dir:
            cache_path = Path(cache_dir)
            cache_path.mkdir(parents=True, exist_ok=True)
            
            if use_lmdb and _LMDB_AVAILABLE:
                lmdb_path = cache_path / "micro_env_features.lmdb"
                try:
                    # Use map_size (auto-growth strategy via configured size).
                    lmdb_env = lmdb.open(
                        str(lmdb_path),
                        map_size=self._lmdb_map_size,
                        subdir=False,
                        create=True,
                        lock=True, 
                        readahead=False, 
                        meminit=False
                    )
                    # Load existing entries from LMDB.
                    with lmdb_env.begin(write=False) as txn:
                        cursor = txn.cursor()
                        for pid in list(remaining_ids):
                            payload = cursor.get(pid.encode("utf-8"))
                            if payload is not None:
                                try:
                                    feat = safe_pickle_loads(payload)
                                    # [Fix] Validate feature dimension (must be 6)
                                    if len(feat.shape) == 2 and feat.shape[1] == 6:
                                        results[pid] = feat
                                        lmdb_loaded_ids.add(pid)
                                        remaining_ids.remove(pid)
                                except Exception:
                                    continue
                    if results:
                        logger.info(f" LMDB Load, {len(results)} ")
                except Exception as e:
                    logger.warning(f" micro_env LMDB Failed: {e}, Use ")
                    if lmdb_env:
                        lmdb_env.close()
                        lmdb_env = None

            if not lmdb_env and remaining_ids:
                micro_env_cache_path = cache_path / "micro_env_cache.pkl"
                if micro_env_cache_path.exists():
                    try:
                        with open(micro_env_cache_path, 'rb') as f:
                            pickle_results = safe_pickle_load(f)
                            for pid in list(remaining_ids):
                                if pid in pickle_results:
                                    feat = pickle_results[pid]
                                    if len(feat.shape) == 2 and feat.shape[1] == 6:
                                        results[pid] = feat
                                        lmdb_loaded_ids.add(pid)
                                        remaining_ids.remove(pid)
                        logger.info(f" Pickle Load, {len(results)} ")
                    except Exception as e:
                        logger.warning(f"Load Failed: {e}")
        
        # 0.5 If save_to_h5 is enabled, ensure LMDB-loaded entries also exist in HDF5.
        # Otherwise, LazyProteinEntry may not be able to load them.
        if save_to_h5 and lmdb_loaded_ids:
            try:
                # Check whether entries exist in HDF5.
                proteins_group = self._get_proteins_group("r")
                missing_in_h5 = {}
                for pid in lmdb_loaded_ids:
                    # Check both the group and the dataset.
                    in_h5 = False
                    if pid in proteins_group:
                        pg = proteins_group[pid]
                        if "micro_env_features" in pg:
                            in_h5 = True
                    
                    if not in_h5:
                        missing_in_h5[pid] = results[pid]
                
                if missing_in_h5:
                    logger.info(f" {len(missing_in_h5)} LMDB HDF5,.")
                    # Retry mechanism for HDF5 writing
                    max_retries = 1 # [Optimization] Reduce retries to avoid blocking
                    for attempt in range(max_retries):
                        try:
                            self.save_micro_environment_to_h5(missing_in_h5)
                            break
                        except Exception as e:
                            if "file is already open" in str(e):
                                logger.warning(f"HDF5,Skip (Data LMDB ): {e}")
                                break
                            
                            if attempt < max_retries - 1:
                                logger.warning(f" LMDB HDF5 Failed ({attempt+1}/{max_retries}): {e},.")
                                time.sleep(1)
                            else:
                                logger.warning(f" LMDB HDF5 Failed (Error): {e}")
            except Exception as e:
                logger.error(f" LMDB HDF5: {e}")

        # 1. Next, try loading from HDF5 (fallback; best-effort).
        if remaining_ids and save_to_h5:
            try:
                # Try reading in "r" mode; ignore failures.
                # Note: if a previous HDF5 write failed, data may be unavailable here.
                proteins_group = self._get_proteins_group("r")
                h5_loaded_count = 0
                for pid in list(remaining_ids):
                    if pid in proteins_group and "micro_env_features" in proteins_group[pid]:
                        try:
                            feat = proteins_group[pid]["micro_env_features"][()]
                            if feat is not None and feat.size > 0 and len(feat.shape) == 2 and feat.shape[1] == 6:
                                results[pid] = feat
                                remaining_ids.remove(pid)
                                h5_loaded_count += 1
                        except Exception:
                            pass  # Failed to read one entry; ignore.
                
                if h5_loaded_count > 0:
                    logger.info(f" HDF5 Load {h5_loaded_count} Protein ")
            except Exception as e:
                logger.warning(f" HDF5 Failed (): {e}")

        # 3. Compute the remaining entries.
        if not remaining_ids:
            if lmdb_env:
                lmdb_env.close()
            return results
            
        logger.info(f"Start {len(remaining_ids)} Protein (Use {self.num_workers} ).")
        
        start_time = time.time()
        
        # Parallel computation with a process pool.
        newly_computed = {}
        with ProcessPoolExecutor(max_workers=self.num_workers) as executor:
            # Submit tasks in batches to avoid memory issues.
            batch_size = 500
            for i in range(0, len(remaining_ids), batch_size):
                batch_ids = remaining_ids[i:i+batch_size]
                futures = [executor.submit(_compute_single_protein_micro_env, pid, self.pdb_dir) for pid in batch_ids]
                
                current_batch_results = {}
                for future in futures:
                    try:
                        pid, features = future.result()
                        if features is not None:
                            results[pid] = features
                            current_batch_results[pid] = features
                            newly_computed[pid] = features
                    except Exception as e:
                        logger.error(f" Protein Failed: {e}")
                
                # Flush to LMDB promptly.
                lmdb_success = False
                if lmdb_env and current_batch_results:
                    try:
                        with lmdb_env.begin(write=True) as txn:
                            for pid, feat in current_batch_results.items():
                                txn.put(pid.encode("utf-8"), pickle.dumps(feat, protocol=pickle.HIGHEST_PROTOCOL))
                        lmdb_success = True
                    except Exception as e:
                        logger.warning(f" LMDB Failed: {e}")

                # Flush to HDF5 promptly (enables resumability).
                # [Optimization] If LMDB write succeeds, HDF5 write becomes optional (best effort).
                # Avoid training stalls caused by HDF5 file locks.
                if save_to_h5 and current_batch_results:
                    try:
                        self.save_micro_environment_to_h5(current_batch_results)
                    except Exception as e:
                        if lmdb_success:
                            logger.debug(f"HDF5 Skip (Save LMDB): {e}")
                        else:
                            logger.warning(f"HDF5 Failed LMDB Unavailable: {e}")
                
                if (i + batch_size) % 2000 == 0 or (i + batch_size) >= len(remaining_ids):
                    logger.info(f" {min(i + batch_size, len(remaining_ids))}/{len(remaining_ids)} Protein.")
                    
        duration = time.time() - start_time
        logger.info(f" Completed, {duration:.2f}, {len(newly_computed)} Protein")
        
        # 5. If using Pickle cache and new entries were computed, persist them.
        if not lmdb_env and micro_env_cache_path and newly_computed:
            try:
                # Rewriting the whole pickle can be slow, but it is a fallback when LMDB is unavailable.
                with open(micro_env_cache_path, 'wb') as f:
                    pickle.dump(results, f)
                logger.info(f" Save Pickle: {micro_env_cache_path}")
            except Exception as e:
                logger.warning(f"Save Failed: {e}")
        
        if lmdb_env:
            lmdb_env.close()
                
        return results

    def save_micro_environment_to_h5(self, micro_env_dict: Dict[str, np.ndarray]) -> None:
        """Persist micro-environment features into the HDF5 file.

        Intentionally disabled to avoid HDF5 file-locking issues; features are
        kept in the in-memory cache instead (see ``save_micro_environment_features``).
        """
        return

    def save_micro_environment_features(self, micro_env_dict: Dict[str, np.ndarray], cache_dir: str = None) -> None:
        """
        Update the in-memory cache for on-demand micro-environment features.

        HDF5/LMDB persistence is intentionally disabled for the same reason as
        ``save_micro_environment_to_h5``.
        """
        if not micro_env_dict:
            return
        cache = getattr(self, '_micro_env_cache_external', None)
        if cache is not None:
            cache.update(micro_env_dict)

    def preload_protein_features(self, protein_ids: List[str], 
                               cache_dir: str = None) -> Dict[str, Any]:
        """
        Preload features for the specified proteins into memory or cache files.
        
        Args:
            protein_ids: List of protein IDs to preload.
            cache_dir: Cache directory path.
            
        Returns:
            Dict: In lazy-loading mode, returns prepared LazyProteinEntry objects (with precomputed micro-env
            features injected when available). In eager mode, returns a full protein feature dictionary.
        """
        logger.info(f" Load {len(protein_ids)} Protein.")

        start_time = time.time()
        
        # Precompute micro-environment features (single pass; significantly improves downstream training speed).
        micro_env_data = {}
        if self.pdb_dir:
            micro_env_data = self.precompute_micro_environment(protein_ids, cache_dir=cache_dir)

        if self.lazy_loading:
            # In lazy-loading mode, build and return LazyProteinEntry objects so batch_extract_features can read
            # features via the entry.
            proteins_group = self._get_proteins_group("r")
            protein_features = {}
            
            # Use self._lazy_cache to avoid creating duplicate objects.
            for pid in protein_ids:
                if pid not in proteins_group:
                    continue
                
                pg = proteins_group[pid]
                if "sequence_features" not in pg:
                    continue

                if pid in self._lazy_cache:
                    entry = self._lazy_cache[pid]
                else:
                    entry = LazyProteinEntry(pid, pg, self.fasta_dir, self.pdb_dir)
                    self._lazy_cache[pid] = entry
                
                # Inject precomputed micro-environment features.
                if pid in micro_env_data:
                    entry.micro_env_features = micro_env_data[pid]
                
                protein_features[pid] = entry

            load_time = time.time() - start_time
            logger.info(
                " Load Completed, %d Protein LazyEntry (%d ), %.2f ",
                len(protein_features),
                len(micro_env_data),
                load_time
            )
            return protein_features

        # Eager mode
        protein_features: Dict[str, Any] = {}

        cache_path: Optional[Path] = None
        lmdb_env: Optional["lmdb.Environment"] = None
        use_lmdb_cache = False

        if cache_dir:
            cache_path = Path(cache_dir)
            cache_path.mkdir(parents=True, exist_ok=True)

            if _LMDB_AVAILABLE:
                lmdb_path = cache_path / LMDB_CACHE_FILENAME
                try:
                    lmdb_env = lmdb.open(
                        str(lmdb_path),
                        map_size=self._lmdb_map_size,
                        subdir=False,
                        create=True,
                        lock=True,
                        readahead=True,
                        max_readers=max(64, self.num_workers * 4),
                    )
                    use_lmdb_cache = True
                    logger.debug("Use LMDB: %s", lmdb_path)
                except Exception as exc:  # pragma: no cover - unexpected environment issues
                    logger.warning(" LMDB Failed, Pickle: %s", exc)
                    lmdb_env = None
            else:
                logger.warning(" lmdb, Pickle ")

        def _write_batch_to_lmdb(env: Optional["lmdb.Environment"], items: Dict[str, Dict[str, Any]]) -> None:
            if env is None or not items:
                return

            serialized = {pid: pickle.dumps(features, protocol=pickle.HIGHEST_PROTOCOL) for pid, features in items.items()}
            attempts = 0
            while attempts < 4:
                try:
                    with env.begin(write=True) as txn:
                        for pid, payload in serialized.items():
                            txn.put(pid.encode("utf-8"), payload)
                    env.sync()
                    return
                except lmdb.MapFullError as exc:  # pragma: no cover - requires full map
                    attempts += 1
                    current_size = env.info().get("map_size", self._lmdb_map_size)
                    new_size = max(current_size * 2, current_size + sum(len(v) for v in serialized.values()))
                    logger.warning(
                        "LMDB (%.2f GB), %.2f GB (%d )",
                        current_size / 1024 ** 3,
                        new_size / 1024 ** 3,
                        attempts,
                    )
                    env.set_mapsize(new_size)
                except Exception as exc:  # pragma: no cover - unexpected write error
                    logger.warning(" LMDB Failed: %s", exc)
                    return

        cached_count = 0
        remaining_ids = set(protein_ids)

        try:
            if use_lmdb_cache and lmdb_env is not None and remaining_ids:
                with lmdb_env.begin(write=False) as txn:
                    for protein_id in list(remaining_ids):
                        payload = txn.get(protein_id.encode("utf-8"))
                        if payload is None:
                            continue
                        try:
                            protein_features[protein_id] = safe_pickle_loads(payload)
                            remaining_ids.discard(protein_id)
                            cached_count += 1
                        except Exception as exc:
                            logger.warning(" LMDB Protein %s Failed, Load: %s", protein_id, exc)

                # Migrate legacy Pickle cache files.
                legacy_loaded: Dict[str, Dict[str, Any]] = {}
                if cache_path is not None and remaining_ids:
                    for protein_id in list(remaining_ids):
                        legacy_file = cache_path / f"{protein_id}.pkl"
                        if not legacy_file.exists():
                            continue
                        try:
                            with open(legacy_file, "rb") as fh:
                                features = safe_pickle_load(fh)
                            protein_features[protein_id] = features
                            remaining_ids.discard(protein_id)
                            legacy_loaded[protein_id] = features
                            cached_count += 1
                        except Exception as exc:
                            logger.warning(" %s Failed: %s", legacy_file, exc)

                    if legacy_loaded:
                        _write_batch_to_lmdb(lmdb_env, legacy_loaded)
                        for protein_id in legacy_loaded:
                            legacy_file = cache_path / f"{protein_id}.pkl"
                            try:
                                legacy_file.unlink()
                            except OSError as exc:
                                logger.debug(" %s Failed: %s", legacy_file, exc)

            elif cache_path is not None and remaining_ids:
                # Pickle cache fallback logic.
                for protein_id in list(remaining_ids):
                    cache_file = cache_path / f"{protein_id}.pkl"
                    if not cache_file.exists():
                        continue
                    try:
                        with open(cache_file, "rb") as fh:
                            protein_features[protein_id] = safe_pickle_load(fh)
                        remaining_ids.discard(protein_id)
                        cached_count += 1
                    except Exception as exc:
                        logger.warning("Load %s Failed: %s", cache_file, exc)

            if cache_path is not None:
                logger.info(" Load %d Protein ", cached_count)

            remaining_to_load = list(remaining_ids)
            newly_loaded: Dict[str, Dict[str, Any]] = {}

            if remaining_to_load:
                with h5py.File(self.esm_features_path, "r") as f:
                    proteins_group = f["proteins"]

                    for protein_id in remaining_to_load:
                        if protein_id not in proteins_group:
                            logger.warning("Protein %s ", protein_id)
                            continue

                        protein_group = proteins_group[protein_id]
                        
                        if "sequence_features" not in protein_group:
                            # logger.warning(f"Protein {protein_id} is missing sequence_features; skip")
                            continue

                        features = {
                            "sequence_features": protein_group["sequence_features"][()],
                            "sequence_cls": protein_group["sequence_cls"][()],
                            "sequence_mean": protein_group["sequence_mean"][()],
                        }
                        
                        # Try to load sequence string
                        try:
                            seq_bytes = protein_group.attrs.get("sequence")
                            if isinstance(seq_bytes, bytes):
                                features["sequence_str"] = seq_bytes.decode('utf-8')
                            else:
                                features["sequence_str"] = str(seq_bytes) if seq_bytes is not None else None
                        except Exception:
                            features["sequence_str"] = None

                        if not features["sequence_str"]:
                            features["sequence_str"] = self._load_sequence_from_fasta(protein_id)

                        # Load structure coords if pdb_dir provided
                        features["structure_coords"] = None
                        if self.pdb_dir and bpdb:
                             pdb_path = os.path.join(self.pdb_dir, f"{protein_id}.pdb")
                             if os.path.exists(pdb_path):
                                 try:
                                     parser = bpdb.PDBParser(QUIET=True)
                                     structure = parser.get_structure(protein_id, pdb_path)
                                     coords = []
                                     for model in structure:
                                         for chain in model:
                                             for residue in chain:
                                                 if 'CA' in residue:
                                                     coords.append(residue['CA'].get_coord())
                                         break
                                     if coords:
                                         features["structure_coords"] = np.array(coords, dtype=np.float32)
                                 except Exception:
                                     pass

                        if "structure_features" in protein_group:
                            features.update(
                                {
                                    "structure_features": protein_group["structure_features"][()],
                                    "structure_cls": protein_group["structure_cls"][()],
                                    "structure_mean": protein_group["structure_mean"][()],
                                }
                            )
                        else:
                            features.update(
                                {
                                    "structure_features": None,
                                    "structure_cls": None,
                                    "structure_mean": None,
                                }
                            )

                        protein_features[protein_id] = features
                        newly_loaded[protein_id] = features

                if newly_loaded:
                    if use_lmdb_cache and lmdb_env is not None:
                        _write_batch_to_lmdb(lmdb_env, newly_loaded)
                    elif cache_path is not None:
                        for protein_id, features in newly_loaded.items():
                            cache_file = cache_path / f"{protein_id}.pkl"
                            try:
                                with open(cache_file, "wb") as fh:
                                    pickle.dump(features, fh)
                            except Exception as exc:
                                logger.warning("Save %s Failed: %s", cache_file, exc)

        finally:
            if lmdb_env is not None:
                lmdb_env.close()

        # Ensure all loaded features include precomputed micro-environment features (eager mode).
        if micro_env_data:
            for pid, feat in protein_features.items():
                if pid in micro_env_data:
                    if isinstance(feat, dict):
                        if "micro_env_features" not in feat or feat["micro_env_features"] is None:
                            feat["micro_env_features"] = micro_env_data[pid]

        load_time = time.time() - start_time
        if protein_features:
            average_time = load_time / len(protein_features)
            logger.info(" LoadCompleted, %.2f, Protein %.3f ", load_time, average_time)
        else:
            logger.warning(" Load Protein, %.2f ", load_time)

        return protein_features
    
    def batch_extract_features_generator(
        self,
        data: pd.DataFrame,
        protein_features: Dict[str, Any],
        window_size: int = 61,
        local_window_size: int = 31,
        target_ptm_type: str = 'phosphorylation',
    ) -> Generator[Dict, None, None]:
        """
        Generator version of batch feature extraction, yielding samples one by one to reduce memory usage.
        """
        logger.info(f"Start {len(data)} Samples.")
        
        half_window = window_size // 2
        local_half_window = local_window_size // 2
        target_ptm_label = str(target_ptm_type).strip()

        count = 0
        for idx, row in data.iterrows():
            uniprot_id = row['uniprot_id']
            position = row['position']

            entry = protein_features.get(uniprot_id)
            if entry is None:
                logger.warning(f"SkipSamples {uniprot_id}:{position},Protein Load")
                continue

            try:
                if isinstance(entry, LazyProteinEntry):
                    seq_dataset = entry.sequence_dataset
                    if seq_dataset is None:
                        logger.warning("Protein %s Load Unavailable,SkipSamples", uniprot_id)
                        continue
                    seq_len = entry.sequence_length
                    structure_dataset = entry.structure_dataset
                    struct_mean_raw = entry.structure_mean
                    structure_mean = None if struct_mean_raw is None else np.asarray(struct_mean_raw, dtype=np.float32)
                    struct_cls_raw = entry.structure_cls
                    structure_cls = None if struct_cls_raw is None else np.asarray(struct_cls_raw, dtype=np.float32)
                    structure_coords = entry.structure_coords
                    seq_mean_raw = entry.sequence_mean
                    if seq_mean_raw is None:
                        feature_dim = int(seq_dataset.shape[1]) if seq_dataset.ndim == 2 else 0
                        sequence_mean = np.zeros((feature_dim,), dtype=np.float32)
                    else:
                        sequence_mean = np.asarray(seq_mean_raw, dtype=np.float32)
                else:
                    features = entry
                    seq_dataset = features['sequence_features']
                    seq_len = len(seq_dataset)
                    structure_dataset = features.get('structure_features')
                    structure_mean = features.get('structure_mean')
                    structure_cls = features.get('structure_cls')
                    sequence_mean = features['sequence_mean']

                pos_idx = position - 1  # Convert to 0-indexed

                if pos_idx < 0 or pos_idx >= seq_len:
                    logger.warning(f" {position} Protein {uniprot_id} ")
                    continue

                # Extract sequence window features.
                seq_window = self._extract_window_features(
                    seq_dataset, pos_idx, window_size, half_window
                )

                seq_local = self._extract_window_features(
                    seq_dataset, pos_idx, local_window_size, local_half_window
                )

                # Extract structure window features.
                struct_window = None
                struct_local = None
                micro_env_features = None

                if structure_dataset is not None:
                    struct_window = self._extract_window_features(
                        structure_dataset, pos_idx, window_size, half_window
                    )

                    struct_local = self._extract_window_features(
                        structure_dataset, pos_idx, local_window_size, local_half_window
                    )
                    
                    # Try to obtain micro-environment features.
                    micro_env_all = None
                    if isinstance(entry, LazyProteinEntry):
                        micro_env_all = entry.micro_env_features
                    elif isinstance(entry, dict):
                        micro_env_all = entry.get("micro_env_features")
                    
                    if micro_env_all is not None and pos_idx < len(micro_env_all):
                        micro_env_features = micro_env_all[pos_idx]
                    elif structure_coords is not None:
                        # Compute on demand.
                        if self._missing_micro_env_warning_count < 5:
                            logger.warning(f"Protein {uniprot_id}, (Training ).")
                        elif self._missing_micro_env_warning_count == 5:
                            logger.warning(" 5 Protein, Warning.")
                        self._missing_micro_env_warning_count += 1
                        
                        micro_env_features = self._compute_single_residue_micro_env(structure_coords, pos_idx)

                ptm_type_raw = row['ptm_type'] if 'ptm_type' in row else target_ptm_label
                ptm_type = _sanitize_ptm_type(ptm_type_raw, target_ptm_type, self._ptm_override_cache, "batch_extract_features")

                label_value = row['label'] if 'label' in row else None
                has_label = label_value is not None and not pd.isna(label_value)
                target_label = int(label_value) if has_label else 0

                sample = {
                    'uniprot_id': uniprot_id,
                    'position': position,
                    'residue': row['residue'],
                    'ptm_type': ptm_type,
                    'ptm_type_raw': ptm_type_raw,
                    'target_ptm_type': target_ptm_label,
                    'sequence_features': seq_window,
                    'local_features': seq_local,
                    'global_features': sequence_mean,
                    'structure_features': struct_window,
                    'structure_local': struct_local,
                    'structure_global': structure_mean,
                    'structure_cls_vector': structure_cls,
                    'micro_env_features': micro_env_features,
                    'is_target_ptm': target_label,
                    'is_phosphorylated': target_label,
                    'has_label': has_label,
                    'label': target_label if has_label else None,
                    'sequence_length': seq_len
                }

                yield sample
                count += 1

                # Progress report.
                if count % 1000 == 0:
                    logger.info(f" {count}/{len(data)} Samples")

            except Exception as e:
                logger.error(f" Samples {uniprot_id}:{position}: {e}")
                continue

    def batch_extract_features(
        self,
        data: pd.DataFrame,
    protein_features: Dict[str, Any],
        window_size: int = 61,
        local_window_size: int = 31,
        target_ptm_type: str = 'phosphorylation',
    ) -> List[Dict]:
        """
        Batch extract features.
        
        Args:
            data: DataFrame containing sample metadata.
            protein_features: Preloaded protein features.
            window_size: Window size.
            local_window_size: Local window size.
            
        Returns:
            List: Processed sample list.
        """
        logger.info(f" {len(data)} Samples.")
        
        start_time = time.time()
        processed_samples = []
        
        half_window = window_size // 2
        local_half_window = local_window_size // 2
        target_ptm_label = str(target_ptm_type).strip()

        for idx, row in data.iterrows():
            uniprot_id = row['uniprot_id']
            position = row['position']

            entry = protein_features.get(uniprot_id)
            if entry is None:
                logger.warning(f"SkipSamples {uniprot_id}:{position},Protein Load")
                continue

            try:
                if isinstance(entry, LazyProteinEntry):
                    seq_dataset = entry.sequence_dataset
                    if seq_dataset is None:
                        logger.warning("Protein %s Load Unavailable,SkipSamples", uniprot_id)
                        continue
                    seq_len = entry.sequence_length
                    structure_dataset = entry.structure_dataset
                    struct_mean_raw = entry.structure_mean
                    structure_mean = None if struct_mean_raw is None else np.asarray(struct_mean_raw, dtype=np.float32)
                    struct_cls_raw = entry.structure_cls
                    structure_cls = None if struct_cls_raw is None else np.asarray(struct_cls_raw, dtype=np.float32)
                    structure_coords = entry.structure_coords
                    seq_mean_raw = entry.sequence_mean
                    if seq_mean_raw is None:
                        feature_dim = int(seq_dataset.shape[1]) if seq_dataset.ndim == 2 else 0
                        sequence_mean = np.zeros((feature_dim,), dtype=np.float32)
                    else:
                        sequence_mean = np.asarray(seq_mean_raw, dtype=np.float32)
                else:
                    features = entry
                    seq_dataset = features['sequence_features']
                    seq_len = len(seq_dataset)
                    structure_dataset = features.get('structure_features')
                    structure_mean = features.get('structure_mean')
                    structure_cls = features.get('structure_cls')
                    sequence_mean = features['sequence_mean']

                pos_idx = position - 1  # Convert to 0-indexed

                if pos_idx < 0 or pos_idx >= seq_len:
                    logger.warning(f" {position} Protein {uniprot_id} ")
                    continue

                # Extract sequence window features.
                seq_window = self._extract_window_features(
                    seq_dataset, pos_idx, window_size, half_window
                )

                seq_local = self._extract_window_features(
                    seq_dataset, pos_idx, local_window_size, local_half_window
                )

                # Extract structure window features.
                struct_window = None
                struct_local = None
                micro_env_features = None

                if structure_dataset is not None:
                    struct_window = self._extract_window_features(
                        structure_dataset, pos_idx, window_size, half_window
                    )

                    struct_local = self._extract_window_features(
                        structure_dataset, pos_idx, local_window_size, local_half_window
                    )
                    
                    # Try to obtain micro-environment features.
                    micro_env_all = None
                    if isinstance(entry, LazyProteinEntry):
                        micro_env_all = entry.micro_env_features
                    elif isinstance(entry, dict):
                        micro_env_all = entry.get("micro_env_features")
                    
                    if micro_env_all is not None and pos_idx < len(micro_env_all):
                        micro_env_features = micro_env_all[pos_idx]
                    elif structure_coords is not None:
                        # Compute on demand.
                        if self._missing_micro_env_warning_count < 5:
                            logger.warning(f"Protein {uniprot_id}, (Training ).")
                        elif self._missing_micro_env_warning_count == 5:
                            logger.warning(" 5 Protein, Warning.")
                        self._missing_micro_env_warning_count += 1
                        
                        micro_env_features = self._compute_single_residue_micro_env(structure_coords, pos_idx)

                ptm_type_raw = row['ptm_type'] if 'ptm_type' in row else target_ptm_label
                ptm_type = _sanitize_ptm_type(ptm_type_raw, target_ptm_type, self._ptm_override_cache, "batch_extract_features")

                label_value = row['label'] if 'label' in row else None
                has_label = label_value is not None and not pd.isna(label_value)
                target_label = int(label_value) if has_label else 0

                sample = {
                    'uniprot_id': uniprot_id,
                    'position': position,
                    'residue': row['residue'],
                    'ptm_type': ptm_type,
                    'ptm_type_raw': ptm_type_raw,
                    'target_ptm_type': target_ptm_label,
                    'sequence_features': seq_window,
                    'local_features': seq_local,
                    'global_features': sequence_mean,
                    'structure_features': struct_window,
                    'structure_local': struct_local,
                    'structure_global': structure_mean,
                    'structure_cls_vector': structure_cls,
                    'micro_env_features': micro_env_features,
                    'is_target_ptm': target_label,
                    'is_phosphorylated': target_label,
                    'has_label': has_label,
                    'label': target_label if has_label else None,
                    'sequence_length': seq_len
                }

                processed_samples.append(sample)

                # Progress report.
                if len(processed_samples) % 1000 == 0:
                    logger.info(f" {len(processed_samples)}/{len(data)} Samples")

            except Exception as e:
                logger.error(f" Samples {uniprot_id}:{position}: {e}")
                continue
        
        process_time = time.time() - start_time
        logger.info(f" Completed, {process_time:.2f}, {len(processed_samples)} Samples")
        
        return processed_samples
    
    @staticmethod
    def _extract_window_features(features: np.ndarray, center_pos: int,
                                window_size: int, half_window: int) -> np.ndarray:
        """Extract window features while avoiding repeated stacking and temporary arrays."""
        seq_len, feature_dim = features.shape

        start = center_pos - half_window
        end = start + window_size

        src_start = max(start, 0)
        src_end = min(end, seq_len)
        left_pad = max(0, -start)
        right_pad = max(0, end - seq_len)

        window = np.zeros((window_size, feature_dim), dtype=features.dtype)

        if src_start < src_end:
            dest_start = left_pad
            valid_length = src_end - src_start
            dest_end = dest_start + valid_length
            # Assign by slice to avoid repeated copies.
            window[dest_start:dest_end] = features[src_start:src_end]

        return window

    @staticmethod
    def _compute_single_residue_micro_env(coords: np.ndarray, center_idx: int) -> np.ndarray:
        """Compute the 3-d micro-environment feature for a single residue.

        Features are local density, concavity (distance to neighbour centroid)
        and mean neighbour distance — identical to ``_compute_micro_env_from_coords``
        and ``OnDemandPTMDataset._compute_micro_environment_features``.

        NOTE: the call sites previously referenced a method that was never
        defined, so on-the-fly micro-environment computation raised
        AttributeError and was silently swallowed by a broad ``except``.
        """
        if coords is None or len(coords) == 0:
            return np.zeros(3, dtype=np.float32)

        if center_idx < 0 or center_idx >= len(coords):
            return np.zeros(3, dtype=np.float32)

        center_coord = coords[center_idx]
        dists = np.linalg.norm(coords - center_coord, axis=1)

        # 1. Local density (number of neighbours within 10 Å)
        radius = 10.0
        mask = (dists < radius) & (dists > 1e-6)
        neighbor_indices = np.where(mask)[0]
        local_density = len(neighbor_indices)

        # 2. Concavity (distance to neighbour centroid) and 3. mean neighbour distance
        if local_density > 0:
            centroid = np.mean(coords[neighbor_indices], axis=0)
            dist_to_centroid = float(np.linalg.norm(center_coord - centroid))
            avg_dist = float(np.mean(dists[neighbor_indices]))
        else:
            dist_to_centroid = 0.0
            avg_dist = 0.0

        return np.array([
            local_density / 20.0,
            dist_to_centroid / 5.0,
            avg_dist / 10.0,
        ], dtype=np.float32)
