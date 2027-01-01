"""KFoldCalibrationMixin implementation for the K-fold validation workflow."""

from __future__ import annotations

import json
import logging
import math
import os

from typing import Any, Dict, Optional

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

from utils.metrics import calculate_metrics, calculate_optimal_threshold


class KFoldCalibrationMixin:
    def _tune_threshold_and_calibration(
        self,
        fold_idx: int,
        val_outputs: Dict[str, np.ndarray],
        fold_config: Dict[str, Any],
        fold_output_dir: str,
        fold_logger: logging.Logger,
    ) -> Dict[str, Any]:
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

        # Handle NaNs in metrics values
        def sanitize_metrics(m):
            sanitized = {}
            for k, v in m.items():
                if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
                    sanitized[k] = 0.0
                else:
                    sanitized[k] = v
            return sanitized
            
        calibration_summary["metrics"] = sanitize_metrics(metrics)

        calibration_path = os.path.join(fold_output_dir, "calibration_summary.json")
        try:
            with open(calibration_path, "w", encoding="utf-8") as file:
                json.dump(calibration_summary, file, indent=2)
            fold_logger.info("Calibration Threshold Results Save %s", calibration_path)
        except Exception as e:
            fold_logger.warning(f" SaveCalibrationResults {calibration_path}: {e}")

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
    def _apply_calibration(
        self,
        logits: np.ndarray,
        base_probabilities: Optional[np.ndarray],
        method: str,
        temperature: Optional[float],
        platt_model: Optional[LogisticRegression],
    ) -> np.ndarray:
        if logits.size == 0:
            if base_probabilities is not None:
                return np.asarray(base_probabilities, dtype=np.float64)
            return np.array([], dtype=np.float64)

        method = (method or "none").lower()
        if method == "temperature" and temperature is not None:
            calibrated_logits = logits / max(temperature, 1e-6)
            probs = self._sigmoid(calibrated_logits)
        elif method == "platt" and platt_model is not None:
            probs = platt_model.predict_proba(logits.reshape(-1, 1))[:, 1]
        else:
            if base_probabilities is not None and base_probabilities.size == logits.size:
                probs = base_probabilities
            else:
                probs = self._sigmoid(logits)

        return np.clip(probs, 1e-6, 1 - 1e-6)
    @staticmethod
    def _sigmoid(x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-x))
    def _fit_temperature_scaling(self, logits: np.ndarray, labels: np.ndarray) -> float:
        logits_tensor = torch.tensor(logits, dtype=torch.float32, device=self.device).unsqueeze(1)
        labels_tensor = torch.tensor(labels, dtype=torch.float32, device=self.device).unsqueeze(1)

        log_temperature = torch.zeros(1, requires_grad=True, device=self.device)
        optimizer = torch.optim.LBFGS([log_temperature], lr=0.1, max_iter=50, line_search_fn="strong_wolfe")
        criterion = torch.nn.BCEWithLogitsLoss()

        def closure():
            optimizer.zero_grad()
            scaled_logits = logits_tensor / torch.exp(log_temperature)
            loss = criterion(scaled_logits, labels_tensor)
            loss.backward()
            return loss

        optimizer.step(closure)
        temperature = float(torch.exp(log_temperature).detach().cpu().item())
        return max(temperature, 1e-3)
    @staticmethod
    def _fit_platt_scaling(logits: np.ndarray, labels: np.ndarray) -> LogisticRegression:
        model = LogisticRegression(solver="lbfgs")
        model.fit(logits.reshape(-1, 1), labels.astype(int))
        return model
    def _build_fold_prediction_payload(self, fold_idx: int, calibration_results: Dict[str, Any]) -> Dict[str, Any]:
        logits = calibration_results.get("logits", np.array([]))
        probabilities = calibration_results.get("probabilities", np.array([]))
        predictions = calibration_results.get("predictions", np.array([]))
        labels = calibration_results.get("labels", np.array([]))

        return {
            "fold_idx": fold_idx,
            "predictions": predictions.tolist() if isinstance(predictions, np.ndarray) else list(predictions),
            "probabilities": probabilities.tolist() if isinstance(probabilities, np.ndarray) else list(probabilities),
            "labels": labels.tolist() if isinstance(labels, np.ndarray) else list(labels),
            "logits": logits.tolist() if isinstance(logits, np.ndarray) else list(logits),
            "decision_threshold": calibration_results.get("decision_threshold", 0.5),
            "calibration_method": calibration_results.get("calibration_method", "none"),
            "threshold_metric": calibration_results.get("threshold_metric"),
            "threshold_metric_value": calibration_results.get("threshold_metric_value"),
        }
