import torch
import torch.nn.functional as F
import numpy as np
from sklearn.linear_model import LogisticRegression
from utils.metrics import calculate_metrics, calculate_optimal_threshold


class TrainingCalibrationMixin:
    """Calibration and threshold tuning mixin for :class:`EnhancedPTMsTrainer`."""

    def _apply_calibration(self, logits, apply_calibration=True):
        """Calibrate logits according to config and return probabilities."""
        logits = np.asarray(logits, dtype=np.float64)

        if apply_calibration and self.calibration_method == 'temperature' and self.temperature is not None:
            temp = max(self.temperature, 1e-6)
            scaled_logits = logits / temp
            probabilities = self._sigmoid(scaled_logits)
        elif apply_calibration and self.calibration_method == 'platt' and self.platt_model is not None:
            probabilities = self.platt_model.predict_proba(logits.reshape(-1, 1))[:, 1]
        else:
            probabilities = self._sigmoid(logits)

        return np.clip(probabilities, 1e-6, 1 - 1e-6)

    @staticmethod
    def _sigmoid(x):
        x = np.clip(x, -50, 50)
        return 1.0 / (1.0 + np.exp(-x))

    def _fit_temperature_scaling(self, logits, labels):
        """Fit a temperature-scaling factor on the validation set."""
        logits_tensor = torch.tensor(logits, dtype=torch.float32, device=self.device).unsqueeze(1)
        labels_tensor = torch.tensor(labels, dtype=torch.float32, device=self.device).unsqueeze(1)

        log_temperature = torch.zeros(1, requires_grad=True, device=self.device)
        optimizer = torch.optim.LBFGS([log_temperature], lr=0.1, max_iter=50, line_search_fn='strong_wolfe')

        def closure():
            optimizer.zero_grad()
            temperature = torch.exp(log_temperature)
            scaled_logits = logits_tensor / temperature
            loss = F.binary_cross_entropy_with_logits(scaled_logits, labels_tensor)
            loss.backward()
            return loss

        optimizer.step(closure)
        temperature = float(torch.exp(log_temperature).detach().cpu().item())
        return max(temperature, 1e-3)

    def _fit_platt_scaling(self, logits, labels):
        """Fit a Platt scaling model."""
        if len(np.unique(labels)) < 2:
            raise ValueError("Platt Validation Samples")
        model = LogisticRegression(solver='lbfgs')
        model.fit(logits.reshape(-1, 1), labels.astype(int))
        return model

    def _tune_threshold_and_calibration(self):
        """Tune calibration parameters and decision threshold on the validation set."""
        need_calibration = self.calibration_method in {'temperature', 'platt'}
        if not (self.optimize_threshold or need_calibration):
            self.logger.info("SkipThreshold Calibration ")
            return

        self.logger.info("Start Validation Threshold CalibrationParameters")
        val_logits, val_probs, val_labels, _, _ = self._collect_predictions(self.val_loader, apply_calibration=False)

        # Calibration
        if self.calibration_method == 'temperature':
            try:
                self.temperature = self._fit_temperature_scaling(val_logits, val_labels)
                self.logger.info(f" Completed,: {self.temperature:.4f}")
                val_probs = self._apply_calibration(val_logits, apply_calibration=True)
            except Exception as e:
                self.logger.warning(f" Failed, CalibrationProbabilities: {e}")
                self.temperature = 1.0
                val_probs = self._apply_calibration(val_logits, apply_calibration=False)
        elif self.calibration_method == 'platt':
            try:
                self.platt_model = self._fit_platt_scaling(val_logits, val_labels)
                self.logger.info("Platt Completed")
                val_probs = self._apply_calibration(val_logits, apply_calibration=True)
            except Exception as e:
                self.logger.warning(f"Platt Failed, CalibrationProbabilities: {e}")
                self.platt_model = None
                val_probs = self._apply_calibration(val_logits, apply_calibration=False)
        else:
            # No calibration
            val_probs = self._apply_calibration(val_logits, apply_calibration=False)

        # Threshold tuning
        if self.optimize_threshold:
            try:
                best_thresh, best_score = calculate_optimal_threshold(
                    val_labels,
                    val_probs,
                    metric=self.threshold_metric,
                    min_precision=self.config.get('threshold_min_precision', 0.0),
                    min_specificity=self.config.get('threshold_min_specificity', 0.0),
                    min_recall=self.config.get('threshold_min_recall', 0.0)
                )
                self.decision_threshold = float(best_thresh)
                self.logger.info(f"Threshold Completed: metric={self.threshold_metric}, threshold={best_thresh:.4f}, score={best_score:.4f}")
            except Exception as e:
                self.logger.warning(f"Threshold Failed,Use 0.5: {e}")
                self.decision_threshold = 0.5

        # Record validation performance
        val_predictions = (val_probs >= self.decision_threshold).astype(int)
        val_metrics = calculate_metrics(
            y_true=val_labels,
            y_pred=val_predictions,
            y_prob=val_probs,
            threshold=self.decision_threshold,
            prefix='val_post_' if not any(k.startswith('val_post_') for k in self.training_history.keys()) else 'val_post_'
        )

        for key, value in val_metrics.items():
            self.training_history.setdefault(key, []).append(float(value))

        self.training_history['decision_threshold'] = self.decision_threshold
        self.training_history['calibration_method'] = self.calibration_method
        self.training_history['temperature'] = self.temperature

        self.logger.info("Validation:")
        for key, value in val_metrics.items():
            self.logger.info(f"  {key}: {value:.4f}")

        # Save training history with threshold-tuning results
        self._save_training_history()
