"""KFoldEnsembleMixin implementation for the K-fold validation workflow."""

from __future__ import annotations

import copy
import json
import os

from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression

from utils.common_utils import safe_torch_load

from utils.metrics import calculate_metrics, calculate_optimal_threshold
from utils.model_utils import ModelManager


class KFoldEnsembleMixin:
    def evaluate_ensemble_on_test_set(self, test_loader) -> Dict[str, Any]:
        """
        Evaluate the K-fold ensemble on an independent test set.
        Uses the mean probability across all folds as the final prediction.
        """
        if not self.fold_models:
            self.logger.info("No fold models loaded; trying to discover models from the output directory.")
            self.discover_and_load_models()

        if not self.fold_models:
            self.logger.warning("No fold models available; skipping ensemble evaluation.")
            return None

        print(f"\n{'=' * 80}")
        print(f"Ensemble test evaluation ({len(self.fold_models)} models)")
        print(f"{'=' * 80}")

        all_fold_probs = []
        test_labels = None
        test_metadata = {} # Collect metadata once

        # Run inference with each fold model
        for fold_idx, model_state in enumerate(self.fold_models):
            print(f"Evaluating fold {fold_idx + 1} model...")
            
            # Create a model instance.
            # Note: this uses the original config; inference-specific tweaks may be needed.
            fold_config = copy.deepcopy(self.config)
            
            # Ensure architecture configuration is consistent
            model_manager = ModelManager(fold_config, self.device)
            model = model_manager.create_model()
            
            # Load weights
            model.load_state_dict(model_state)
            model.to(self.device)
            model.eval()
            
            # Inference
            fold_outputs = self._collect_outputs(model, test_loader)
            probs = fold_outputs['probabilities']
            
            if test_labels is None:
                test_labels = fold_outputs['labels']
                # Collect metadata
                for key in ["uniprot_id", "position", "residue", "ptm_type"]:
                    if key in fold_outputs:
                        test_metadata[key] = fold_outputs[key]
            else:
                # Basic consistency check for labels
                if len(test_labels) != len(fold_outputs['labels']):
                     self.logger.warning("Fold %d produced inconsistent label count; results may be invalid.", fold_idx + 1)

            all_fold_probs.append(probs)
        
        if not all_fold_probs:
            return None

        # Mean probability across folds
        avg_probs = np.mean(all_fold_probs, axis=0)
        predictions = (avg_probs >= 0.5).astype(int) # Default threshold: 0.5

        # Compute metrics
        metrics_prefix = "ensemble_test_"
        metrics = calculate_metrics(
            y_true=test_labels,
            y_pred=predictions,
            y_prob=avg_probs,
            threshold=0.5,
            prefix=metrics_prefix
        )

        print("\nEnsemble test results:")
        for k, v in metrics.items():
            if 'acc' in k or 'f1' in k or 'auc' in k:
                print(f"  {k}: {v:.4f}")

        # Save predictions
        if self.save_predictions:
            # Build a detailed prediction table including metadata
            rows = []
            for i in range(len(test_labels)):
                row = {
                    'true_label': int(test_labels[i]),
                    'predicted_label': int(predictions[i]),
                    'probability': float(avg_probs[i]),
                }
                # Add metadata columns
                for key in ["uniprot_id", "position", "residue", "ptm_type"]:
                    if key in test_metadata:
                        row[key] = test_metadata[key][i]
                
                rows.append(row)
            
            output_path = os.path.join(self.kfold_dir, "ensemble_test_predictions.csv")
            pd.DataFrame(rows).to_csv(output_path, index=False)
            print(f"Saved predictions: {output_path}")
            metrics[f'{metrics_prefix}predictions_csv'] = output_path

        return metrics
    def discover_and_load_models(self) -> int:
        """
        Discover and load trained fold models from the output directory.

        Returns:
            int: Number of successfully loaded models.
        """
        self.fold_models = []
        loaded_count = 0
        
        for fold_idx in range(self.k_splits):
            fold_dir = os.path.join(self.kfold_dir, f"fold_{fold_idx + 1}")
            if not os.path.isdir(fold_dir):
                continue
                
            # Prefer best_model.pt (saved by EnhancedTrainingManager).
            # Otherwise fall back to best_model_fold_X.pth (saved by KFoldValidator).
            possible_paths = [
                os.path.join(fold_dir, "best_model.pt"),
                os.path.join(fold_dir, f"best_model_fold_{fold_idx + 1}.pth"),
                os.path.join(fold_dir, "final_model.pt")
            ]
            
            model_path = None
            for path in possible_paths:
                if os.path.exists(path):
                    model_path = path
                    break
            
            if model_path:
                try:
                    state_dict = safe_torch_load(model_path, map_location=self.device)
                    self.fold_models.append(state_dict)
                    loaded_count += 1
                    self.logger.info(f" Load Fold {fold_idx + 1} Model: {model_path}")
                except Exception as e:
                    self.logger.error(f"Load Fold {fold_idx + 1} ModelFailed ({model_path}): {e}")
            else:
                self.logger.warning(f" Fold {fold_idx + 1} Model ")
        
        if loaded_count > 0:
            self.logger.info(f" Load {loaded_count}/{self.k_splits} Fold Model")
        else:
            self.logger.warning(f" {self.kfold_dir} Fold Model")
            
        return loaded_count

        logits = val_outputs.get("logits", np.array([]))
        base_probabilities = val_outputs.get("probabilities", np.array([]))
        labels = val_outputs.get("labels", np.array([]))

        if labels.size == 0:
            fold_logger.warning("Validation LabelsSamples,SkipCalibration Threshold ")
            summary = {
                "fold_idx": fold_idx,
                "calibration_method": "none",
                "decision_threshold": fold_config.get("decision_threshold", 0.5),
                "threshold_metric": fold_config.get("threshold_metric", self.config.get("threshold_metric", "f1")),
                "threshold_metric_value": None,
                "temperature": None,
                "platt_coefficients": None,
                "platt_intercept": None,
                "metrics": {},
            }
            self.fold_calibration_params.append(summary)
            return {
                "logits": logits,
                "probabilities": base_probabilities,
                "predictions": val_outputs.get("predictions", np.array([])),
                "labels": labels,
                "decision_threshold": summary["decision_threshold"],
                "calibration_method": "none",
                "metrics": {},
            }

        calibration_method = (
            fold_config.get("calibration_method", self.config.get("calibration_method", "none")) or "none"
        ).lower()
        optimize_threshold = bool(
            fold_config.get("optimize_threshold", self.config.get("optimize_threshold", False))
        )
        threshold_metric = fold_config.get("threshold_metric", self.config.get("threshold_metric", "f1"))
        decision_threshold = float(fold_config.get("decision_threshold", 0.5))

        temperature: Optional[float] = None
        platt_model: Optional[LogisticRegression] = None
        threshold_metric_value: Optional[float] = None

        unique_labels = np.unique(labels)
        if calibration_method == "temperature" and unique_labels.size > 1:
            try:
                temperature = self._fit_temperature_scaling(logits, labels)
                fold_logger.info(" Completed,T=%.4f", temperature)
            except Exception as exc:  # pylint: disable=broad-except
                fold_logger.error(" Failed: %s", exc)
                temperature = None
                calibration_method = "none"
        elif calibration_method == "platt" and unique_labels.size > 1:
            try:
                platt_model = self._fit_platt_scaling(logits, labels)
                fold_logger.info("Platt Completed")
            except Exception as exc:  # pylint: disable=broad-except
                fold_logger.error("Platt Failed: %s", exc)
                platt_model = None
                calibration_method = "none"
        elif calibration_method in {"temperature", "platt"}:
            fold_logger.warning("Validation,SkipProbabilitiesCalibration")
            calibration_method = "none"

        calibrated_probabilities = self._apply_calibration(
            logits, base_probabilities, calibration_method, temperature, platt_model
        )

        if optimize_threshold:
            try:
                decision_threshold, threshold_metric_value = calculate_optimal_threshold(
                    labels, calibrated_probabilities, metric=threshold_metric
                )
                fold_logger.info(
                    "Threshold (%s) -> threshold=%.4f, score=%.4f",
                    threshold_metric,
                    decision_threshold,
                    threshold_metric_value if threshold_metric_value is not None else float("nan"),
                )
            except Exception as exc:  # pylint: disable=broad-except
                fold_logger.error("Threshold Failed,Use Threshold %.4f: %s", decision_threshold, exc)
                threshold_metric_value = None

        predictions = (calibrated_probabilities >= decision_threshold).astype(int)
        metrics = calculate_metrics(
            y_true=labels,
            y_pred=predictions,
            y_prob=calibrated_probabilities,
            threshold=decision_threshold,
            prefix="val_post_",
        )

        fold_logger.info(" Calibration: %s, Threshold: %.4f", calibration_method, decision_threshold)

        calibration_summary = {
            "fold_idx": fold_idx,
            "calibration_method": calibration_method,
            "decision_threshold": decision_threshold,
            "threshold_metric": threshold_metric,
            "threshold_metric_value": threshold_metric_value,
            "temperature": temperature,
            "platt_coefficients": platt_model.coef_.tolist() if platt_model is not None else None,
            "platt_intercept": platt_model.intercept_.tolist() if platt_model is not None else None,
            "metrics": metrics,
        }

        calibration_path = os.path.join(fold_output_dir, "calibration_summary.json")
        with open(calibration_path, "w", encoding="utf-8") as file:
            json.dump(calibration_summary, file, indent=2)
        fold_logger.info("Calibration Threshold Results Save %s", calibration_path)

        calibration_summary["calibration_summary_path"] = calibration_path
        self.fold_calibration_params.append(calibration_summary)

        return {
            "logits": logits,
            "probabilities": calibrated_probabilities,
            "predictions": predictions,
            "labels": labels,
            "decision_threshold": decision_threshold,
            "calibration_method": calibration_method,
            "temperature": temperature,
            "platt_coefficients": calibration_summary["platt_coefficients"],
            "platt_intercept": calibration_summary["platt_intercept"],
            "metrics": metrics,
            "threshold_metric": threshold_metric,
            "threshold_metric_value": threshold_metric_value,
            "calibration_summary_path": calibration_path,
        }
