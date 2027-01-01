#!/usr/bin/env python
"""FluxSites PTM site prediction pipeline.

Load a protein (ESM sequence + structure features) and predict which residues
are likely to carry a given post-translational modification (PTM).

Pipeline:
    config + checkpoint  ->  build model
    positions.csv + esm_features.h5  ->  UnifiedDataProcessor  ->  UnifiedPTMDataset
    DataLoader  ->  model.forward  ->  sigmoid(logits)  ->  prediction CSV

See README.md for usage.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

# Make the fluxsites package importable when running this script directly.
FLUXSITES_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if FLUXSITES_ROOT not in sys.path:
    sys.path.insert(0, FLUXSITES_ROOT)

from data.unified_data_processor import UnifiedDataProcessor, UnifiedPTMDataset  # noqa: E402
from trainer.helpers import adjust_cross_attention_hyperparams  # noqa: E402
from utils.common_utils import custom_collate_fn, safe_torch_load  # noqa: E402
from utils.model_utils import ModelManager  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(
        description="Predict PTM modification sites for a protein.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model", required=True, help="Path to the model checkpoint (.pt state_dict).")
    parser.add_argument("--config", required=True, help="Path to the JSON config used to train the model.")
    parser.add_argument("--features", required=True, help="ESM feature HDF5 file for the protein.")
    parser.add_argument("--positions", required=True,
                        help="CSV of candidate sites (columns: uniprot_id, position[, residue]).")
    parser.add_argument("--out_dir", default="./prediction_output", help="Directory for outputs.")
    parser.add_argument("--ptm_type", default=None,
                        help="Override target PTM type (defaults to the config value).")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="Probability threshold for calling a site modified.")
    parser.add_argument("--batch_size", type=int, default=256, help="Inference batch size.")
    parser.add_argument("--device", default="cuda", help="'cuda', 'cuda:0' or 'cpu'.")
    parser.add_argument("--top_k", type=int, default=10, help="Number of top sites to print.")
    parser.add_argument("--pdb_dir", default=None, help="Optional directory with <uniprot_id>.pdb files.")
    parser.add_argument("--fasta_dir", default=None, help="Optional directory with <uniprot_id>.fasta files.")
    return parser.parse_args()


def resolve_device(requested: str) -> torch.device:
    if requested.startswith("cuda") and not torch.cuda.is_available():
        print("[warn] CUDA not available, falling back to CPU.")
        return torch.device("cpu")
    return torch.device(requested)


def load_config(path: str, ptm_override) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        config = json.load(handle)
    if ptm_override:
        config["target_ptm_type"] = ptm_override
    # Reproduce the same architecture adjustments the trainer applies.
    adjust_cross_attention_hyperparams(config)
    return config


def load_checkpoint(model: torch.nn.Module, path: str, device: torch.device) -> None:
    state = safe_torch_load(path, map_location="cpu")
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            "Checkpoint does not match the model built from --config.\n"
            f"  missing keys: {len(missing)}, unexpected keys: {len(unexpected)}\n"
            f"  first missing: {list(missing)[:5]}\n"
            f"  first unexpected: {list(unexpected)[:5]}\n"
            "Make sure --config is the config used to train --model."
        )
    print(f"[ok] Loaded checkpoint: {path}")


def normalize_positions(positions_csv: str, ptm_type: str, out_dir: str) -> str:
    """Ensure the positions CSV has the columns UnifiedDataProcessor expects."""
    df = pd.read_csv(positions_csv)
    missing = [col for col in ("uniprot_id", "position") if col not in df.columns]
    if missing:
        raise ValueError(f"Positions CSV is missing required columns: {missing}")
    if "residue" not in df.columns:
        df["residue"] = ""
    if "ptm_type" not in df.columns:
        df["ptm_type"] = ptm_type
    normalized_path = os.path.join(out_dir, "positions_normalized.csv")
    df.to_csv(normalized_path, index=False)
    return normalized_path


def build_dataset(config: dict, features_h5: str, positions_csv: str, args) -> UnifiedPTMDataset:
    processor = UnifiedDataProcessor(
        data_path=positions_csv,
        esm_features_path=features_h5,
        pdb_dir=args.pdb_dir,
        fasta_dir=args.fasta_dir,
        window_size=int(config["window_size"]),
        local_window_size=int(config["local_window_size"]),
        target_ptm_type=str(config["target_ptm_type"]),
    )
    processed = processor.prepare_dataset()
    if not processed:
        raise RuntimeError(
            "No valid samples were produced. Check that the protein IDs in the positions CSV "
            "match the protein keys inside the ESM feature HDF5 file."
        )
    dataset = UnifiedPTMDataset(
        processed,
        fixed_window_size=int(config["window_size"]),
        fixed_local_size=int(config["local_window_size"]),
        target_ptm_type=str(config["target_ptm_type"]),
        residue_info=processor.residue_info,
    )
    print(f"[ok] Prepared {len(dataset)} candidate sites.")
    return dataset


def move_batch_to_device(batch: dict, device: torch.device) -> dict:
    """Move every tensor in the batch (including nested dicts) to the device."""
    moved = {}
    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            moved[key] = value.to(device)
        elif isinstance(value, dict):
            moved[key] = move_batch_to_device(value, device)
        else:
            moved[key] = value
    return moved


def run_inference(model, dataset, config, args, device) -> pd.DataFrame:
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=custom_collate_fn,
        num_workers=0,
    )
    records = []
    model.eval()
    with torch.no_grad():
        for step, batch in enumerate(loader, start=1):
            batch = move_batch_to_device(batch, device)
            outputs = model(batch)
            logits = outputs["logits"].view(-1)
            probabilities = torch.sigmoid(logits).cpu().numpy()
            for uid, position, residue, logit, prob in zip(
                batch["uniprot_ids"], batch["positions"], batch["residues"],
                logits.cpu().numpy(), probabilities,
            ):
                records.append({
                    "uniprot_id": uid,
                    "position": int(position),
                    "residue": residue,
                    "logit": float(logit),
                    "probability": float(prob),
                })
            if step % 10 == 0:
                print(f"    predicted {len(records)} sites ...")
    return pd.DataFrame(records)


def summarize(df: pd.DataFrame, threshold: float, top_k: int, ptm_type: str) -> None:
    df["is_site"] = (df["probability"] >= threshold).astype(int)
    n_sites = int(df["is_site"].sum())
    print("\n" + "=" * 68)
    print(f"PTM type           : {ptm_type}")
    print(f"Candidate sites    : {len(df)}")
    print(f"Threshold          : {threshold}")
    print(f"Predicted modified : {n_sites} ({n_sites / max(len(df), 1):.1%})")
    print("-" * 68)
    print(f"Top {top_k} sites by probability:")
    top = df.sort_values("probability", ascending=False).head(top_k)
    for _, row in top.iterrows():
        mark = "*" if row["is_site"] else " "
        print(f"  {mark} {row['uniprot_id']} {row['residue']}{row['position']:<6d} p={row['probability']:.4f}")
    print("=" * 68 + "\n")


def main() -> int:
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    ptm_type_override = args.ptm_type
    config = load_config(args.config, ptm_type_override)
    ptm_type = str(config["target_ptm_type"])
    device = resolve_device(args.device)
    print(f"[info] PTM type={ptm_type}, window={config['window_size']}, "
          f"local_window={config['local_window_size']}, device={device}")

    model = ModelManager(config, device).create_model()
    load_checkpoint(model, args.model, device)

    positions_path = normalize_positions(args.positions, ptm_type, args.out_dir)
    dataset = build_dataset(config, args.features, positions_path, args)

    print("[info] Running inference ...")
    results = run_inference(model, dataset, config, args, device)

    summarize(results, args.threshold, args.top_k, ptm_type)

    results["is_site"] = (results["probability"] >= args.threshold).astype(int)
    results = results.sort_values("probability", ascending=False).reset_index(drop=True)
    out_csv = os.path.join(args.out_dir, "prediction_results.csv")
    results.to_csv(out_csv, index=False)
    print(f"[done] Predictions saved to: {out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
