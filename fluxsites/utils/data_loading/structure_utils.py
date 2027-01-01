import os

import numpy as np

from typing import Optional, Tuple

try:
    from Bio import SeqIO
    import Bio.PDB as bpdb
except ImportError:
    SeqIO = None
    bpdb = None


def _extract_ca_coords_fast(pdb_path: str) -> Optional[np.ndarray]:
    """Quickly extract CA atom coordinates from a PDB file, avoiding Bio.PDB overhead."""
    coords = []
    try:
        with open(pdb_path, 'r') as f:
            for line in f:
                if line.startswith("ATOM  ") and line[12:16].strip() == "CA":
                    try:
                        x = float(line[30:38])
                        y = float(line[38:46])
                        z = float(line[46:54])
                        coords.append([x, y, z])
                    except (ValueError, IndexError):
                        continue
        if coords:
            return np.array(coords, dtype=np.float32)
    except Exception:
        pass
    return None


def load_sequence_from_fasta(protein_id: str, fasta_dir: str) -> Optional[str]:
    """Load a sequence from a FASTA file."""
    if not fasta_dir or not SeqIO:
        return None
    fasta_path = os.path.join(fasta_dir, f"{protein_id}.fasta")
    if not os.path.exists(fasta_path):
        return None
    try:
        record = SeqIO.read(fasta_path, "fasta")
        return str(record.seq)
    except Exception:
        return None


def _compute_micro_env_from_coords(coords: np.ndarray) -> np.ndarray:
    """Compute micro-environment features from a coordinate array (no I/O)."""
    seq_len = len(coords)
    features = np.zeros((seq_len, 3), dtype=np.float32)
    
    # Compute distances per residue.
    for i in range(seq_len):
        center_coord = coords[i]
        dists = np.linalg.norm(coords - center_coord, axis=1)
        
        # 1. Local density (number of neighbors within 10 Å)
        radius = 10.0
        mask = (dists < radius) & (dists > 1e-6)
        neighbor_indices = np.where(mask)[0]
        local_density = len(neighbor_indices)
        
        if local_density > 0:
            neighbor_coords = coords[neighbor_indices]
            centroid = np.mean(neighbor_coords, axis=0)
            dist_to_centroid = np.linalg.norm(center_coord - centroid)
            avg_dist = np.mean(dists[neighbor_indices])
        else:
            dist_to_centroid = 0.0
            avg_dist = 0.0
            
        features[i] = [
            local_density / 20.0,
            dist_to_centroid / 5.0,
            avg_dist / 10.0
        ]
    return features


def _compute_single_protein_micro_env(protein_id: str, pdb_dir: str) -> Tuple[str, Optional[np.ndarray]]:
    """Compute micro-environment features for all residues of a single protein."""
    pdb_path = os.path.join(pdb_dir, f"{protein_id}.pdb")
    if not os.path.exists(pdb_path):
        return protein_id, None
        
    coords = _extract_ca_coords_fast(pdb_path)
    if coords is None:
        return protein_id, None
        
    features = _compute_micro_env_from_coords(coords)
    return protein_id, features
