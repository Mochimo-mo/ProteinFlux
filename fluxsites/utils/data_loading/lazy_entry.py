import os

import numpy as np
import h5py

from typing import Optional

try:
    from Bio import SeqIO
    import Bio.PDB as bpdb
except ImportError:
    SeqIO = None
    bpdb = None

from utils.data_loading.structure_utils import _extract_ca_coords_fast


class LazyProteinEntry:
    """Read window features from HDF5 on demand to avoid loading entire proteins into memory."""

    __slots__ = (
        "protein_id",
        "_group",
        "_sequence_dataset",
        "_sequence_cls_ds",
        "_sequence_mean_ds",
        "_structure_dataset",
        "_structure_cls_ds",
        "_structure_mean_ds",
        "_sequence_cls_cache",
        "_sequence_mean_cache",
        "_structure_cls_cache",
        "_structure_mean_cache",
        "_structure_coords_cache",
        "_micro_env_cache",
        "_sequence_str",
        "pdb_dir",
    )

    def __init__(self, protein_id: str, protein_group: "h5py.Group", fasta_dir: Optional[str] = None, pdb_dir: Optional[str] = None) -> None:
        self.protein_id = protein_id
        self.pdb_dir = pdb_dir
        self._group = protein_group
        
        self._sequence_dataset = None
        self._sequence_cls_ds = None
        self._sequence_mean_ds = None
        self._structure_dataset = None
        self._structure_cls_ds = None
        self._structure_mean_ds = None
        
        # Try to load sequence string from attributes
        try:
            seq_bytes = self._group.attrs.get("sequence")
            if isinstance(seq_bytes, bytes):
                self._sequence_str = seq_bytes.decode('utf-8')
            else:
                self._sequence_str = str(seq_bytes) if seq_bytes is not None else None
        except Exception:
            self._sequence_str = None

        # Fallback to FASTA if sequence is missing
        if not self._sequence_str and fasta_dir:
            self._sequence_str = self._load_sequence_from_fasta(protein_id, fasta_dir)

        self._sequence_cls_cache: Optional[np.ndarray] = None
        self._sequence_mean_cache: Optional[np.ndarray] = None
        self._structure_cls_cache: Optional[np.ndarray] = None
        self._structure_mean_cache: Optional[np.ndarray] = None
        self._structure_coords_cache: Optional[np.ndarray] = None
        self._micro_env_cache: Optional[np.ndarray] = None

    def _load_sequence_from_fasta(self, protein_id: str, fasta_dir: str) -> Optional[str]:
        if not SeqIO:
            return None
        fasta_path = os.path.join(fasta_dir, f"{protein_id}.fasta")
        if not os.path.exists(fasta_path):
            return None
        try:
            record = SeqIO.read(fasta_path, "fasta")
            return str(record.seq)
        except Exception:
            return None

    @property
    def sequence_dataset(self) -> Optional["h5py.Dataset"]:
        if self._sequence_dataset is None and self._group:
            self._sequence_dataset = self._group.get("sequence_features")
        return self._sequence_dataset

    @property
    def structure_dataset(self) -> Optional["h5py.Dataset"]:
        if self._structure_dataset is None and self._group:
            self._structure_dataset = self._group.get("structure_features")
        return self._structure_dataset

    def _cached_array(self, dataset: Optional["h5py.Dataset"], cache_name: str) -> Optional[np.ndarray]:
        if dataset is None:
            return None
        cached = getattr(self, cache_name)
        if cached is None:
            data = dataset[()]
            array = np.asarray(data, dtype=np.float32)
            setattr(self, cache_name, array)
            return array
        return cached

    @property
    def sequence_cls(self) -> Optional[np.ndarray]:
        if self._sequence_cls_ds is None and self._group:
            self._sequence_cls_ds = self._group.get("sequence_cls")
        return self._cached_array(self._sequence_cls_ds, "_sequence_cls_cache")

    @property
    def sequence_mean(self) -> Optional[np.ndarray]:
        if self._sequence_mean_ds is None and self._group:
            self._sequence_mean_ds = self._group.get("sequence_mean")
        return self._cached_array(self._sequence_mean_ds, "_sequence_mean_cache")

    @property
    def structure_cls(self) -> Optional[np.ndarray]:
        if self._structure_cls_ds is None and self.has_structure:
            self._structure_cls_ds = self._group.get("structure_cls")
        return self._cached_array(self._structure_cls_ds, "_structure_cls_cache")

    @property
    def structure_mean(self) -> Optional[np.ndarray]:
        if self._structure_mean_ds is None and self.has_structure:
            self._structure_mean_ds = self._group.get("structure_mean")
        return self._cached_array(self._structure_mean_ds, "_structure_mean_cache")

    @property
    def sequence_length(self) -> int:
        if self.sequence_dataset is None:
            return 0
        return int(self.sequence_dataset.shape[0])

    @property
    def has_structure(self) -> bool:
        return self.structure_dataset is not None

    def clear_cached_vectors(self) -> None:
        """Release cached global vectors to reduce peak memory for long-running jobs."""
        self._sequence_cls_cache = None
        self._sequence_mean_cache = None
        self._structure_cls_cache = None
        self._structure_mean_cache = None

    def close(self) -> None:
        """Detach from underlying HDF5 objects, used during cache eviction."""
        self.clear_cached_vectors()
        self._group = None
        self._sequence_dataset = None
        self._sequence_cls_ds = None
        self._sequence_mean_ds = None
        self._structure_dataset = None
        self._structure_cls_ds = None
        self._structure_mean_ds = None

    @property
    def sequence(self) -> Optional[str]:
        return self._sequence_str

    @property
    def micro_env_features(self) -> Optional[np.ndarray]:
        """Get or compute whole-protein micro-environment features."""
        if self._micro_env_cache is not None:
            return self._micro_env_cache

        # If not cached, try to load from HDF5.
        if self._group and "micro_env_features" in self._group:
            try:
                self._micro_env_cache = self._group["micro_env_features"][()]
                return self._micro_env_cache
            except Exception:
                pass
            
        # If structure coordinates exist, try to compute on the fly.
        coords = self.structure_coords
        if coords is not None:
            try:
                # Compute micro-environment features for the whole protein (per residue).
                # This can be expensive, so it is computed only when needed.
                # To avoid circular imports, keep the core logic here or call a static method.
                features_list = []
                for i in range(len(coords)):
                    feat = DataLoadingOptimizer._compute_single_residue_micro_env(coords, i)
                    features_list.append(feat)
                
                self._micro_env_cache = np.array(features_list, dtype=np.float32)
                return self._micro_env_cache
            except Exception as e:
                # logger.warning(f"Failed to compute micro-environment features on the fly: {e}")
                pass
                
        return None

    @micro_env_features.setter
    def micro_env_features(self, value: np.ndarray):
        self._micro_env_cache = value

    @property
    def structure_coords(self) -> Optional[np.ndarray]:
        if self._structure_coords_cache is not None:
            return self._structure_coords_cache
            
        if not self.pdb_dir:
            return None
            
        pdb_path = os.path.join(self.pdb_dir, f"{self.protein_id}.pdb")
        if not os.path.exists(pdb_path):
            return None
            
        # Prefer the fast parser.
        coords = _extract_ca_coords_fast(pdb_path)
        if coords is not None:
            self._structure_coords_cache = coords
            return coords
            
        # Fallback to Bio.PDB.
        if bpdb:
            try:
                parser = bpdb.PDBParser(QUIET=True)
                structure = parser.get_structure(self.protein_id, pdb_path)
                coords_list = []
                for model in structure:
                    for chain in model:
                        for residue in chain:
                            if 'CA' in residue:
                                coords_list.append(residue['CA'].get_coord())
                    break
                
                if coords_list:
                    self._structure_coords_cache = np.array(coords_list, dtype=np.float32)
                    return self._structure_coords_cache
            except Exception:
                pass
            
        return None
