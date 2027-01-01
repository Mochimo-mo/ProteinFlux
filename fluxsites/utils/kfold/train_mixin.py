"""KFoldTrainMixin implementation for the K-fold validation workflow."""

from __future__ import annotations

import json
import logging
import os

from typing import Any, Dict, List, Optional

import numpy as np
import torch

from utils.data_utils import DataManager
from utils.model_utils import ModelManager
from utils.optimizer_utils import create_optimizer, create_scheduler
from utils.training_utils_enhanced import EnhancedTrainingManager


class KFoldTrainMixin:
    def train_single_fold(
        self,
        fold_idx: int,
        train_loader,
        val_loader,
        data_manager: DataManager,
    ) -> Dict[str, Any]:
        print(f"\n{'=' * 60}")
        print(f"Training Fold {fold_idx + 1}/{self.k_splits}")
        print(f"{'=' * 60}")

        fold_output_dir = os.path.join(self.kfold_dir, f"fold_{fold_idx + 1}")
        os.makedirs(fold_output_dir, exist_ok=True)

        fold_logger = self._setup_fold_logger(fold_output_dir, fold_idx)
        simple_logger = None
        try:
            fold_config = self._create_fold_config(fold_idx, fold_output_dir)
            self._synchronize_critical_config_flags(fold_config)

            fold_logger.info(" TrainingConfig")
            fold_logger.info(
                "use_early_stopping=%s | monitor=%s | patience=%s",
                fold_config.get("use_early_stopping", False),
                fold_config.get("early_stopping_monitor", "val_f1"),
                fold_config.get("early_stopping_patience", 0),
            )
            fold_logger.info(
                "adaptive_dropout=%s | schedule=%s | input_dropout=%.4f",
                fold_config.get("adaptive_dropout", False),
                fold_config.get("dropout_schedule", "none"),
                fold_config.get("input_dropout", fold_config.get("dropout", 0.0)),
            )

            model_manager = ModelManager(fold_config, self.device)
            model = model_manager.create_model()
            fold_logger.info("Model Load Device")

            optimizer = create_optimizer(
                model=model,
                optimizer_name=fold_config.get("optimizer", "adamw"),
                learning_rate=float(fold_config.get("learning_rate", 1e-4)),
                weight_decay=float(fold_config.get("weight_decay", 0.01)),
                betas=fold_config.get("optimizer_betas", (0.9, 0.999)),
                eps=float(fold_config.get("optimizer_eps", 1e-8)),
            )

            scheduler, scheduler_type = create_scheduler(
                optimizer=optimizer,
                scheduler_name=fold_config.get("scheduler", "cosine_with_warmup"),
                train_loader=train_loader,
                epochs=int(fold_config.get("epochs", 100)),
                warmup_steps=fold_config.get("warmup_steps"),
                num_cycles=float(fold_config.get("scheduler_cycles", 0.5)),
                T_max=fold_config.get("scheduler_T_max"),
                step_size=int(fold_config.get("scheduler_step_size", 30)),
                gamma=float(fold_config.get("scheduler_gamma", 0.1)),
                patience=int(fold_config.get("scheduler_patience", 10)),
            )
            fold_config["scheduler_type"] = scheduler_type

            from utils.simple_logger import SimpleLogger  # Delayed import to avoid cycles

            simple_logger = SimpleLogger(fold_output_dir)
            fold_config["logger"] = simple_logger

            self._inspect_first_batch(train_loader, fold_logger)

            training_manager = EnhancedTrainingManager(
                model=model,
                config=fold_config,
                train_loader=train_loader,
                val_loader=val_loader,
                optimizer=optimizer,
                scheduler=scheduler,
                device=self.device,
                output_dir=fold_output_dir,
            )

            training_results = training_manager.train()
            fold_logger.info(
                "TrainingCompleted: best_epoch=%s | best_val_f1=%.4f | training_time=%.2fs",
                training_results.get("best_epoch"),
                training_results.get("best_val_f1", 0.0),
                training_results.get("training_time", 0.0),
            )

            fold_result: Dict[str, Any] = {
                "fold_idx": fold_idx,
                "best_val_acc": training_results.get("best_val_acc", 0.0),
                "best_val_f1": training_results.get("best_val_f1", 0.0),
                "best_val_precision": training_results.get("best_val_precision", 0.0),
                "best_val_recall": training_results.get("best_val_recall", 0.0),
                "best_val_auc": training_results.get("best_val_auc", 0.0),
                "best_val_auprc": training_results.get("best_val_auprc", 0.0),
                "best_val_mcc": training_results.get("best_val_mcc", 0.0),
                "best_val_specificity": training_results.get("best_val_specificity", 0.0),
                "best_val_sensitivity": training_results.get("best_val_sensitivity", 0.0),
                "training_time": training_results.get("training_time", 0.0),
                "best_epoch": training_results.get("best_epoch", 0),
                "total_epochs": training_results.get("total_epochs", 0),
            }

            val_outputs = self._collect_outputs(model, val_loader, fold_logger)
            calibration_results = self._tune_threshold_and_calibration(
                fold_idx=fold_idx,
                val_outputs=val_outputs,
                fold_config=fold_config,
                fold_output_dir=fold_output_dir,
                fold_logger=fold_logger,
            )

            metrics_map = calibration_results.get("metrics", {})
            if metrics_map:
                fold_result.update(
                    {
                        "best_val_acc": metrics_map.get("val_post_accuracy", fold_result["best_val_acc"]),
                        "best_val_f1": metrics_map.get("val_post_f1", fold_result["best_val_f1"]),
                        "best_val_precision": metrics_map.get(
                            "val_post_precision", fold_result["best_val_precision"]
                        ),
                        "best_val_recall": metrics_map.get("val_post_recall", fold_result["best_val_recall"]),
                        "best_val_auc": metrics_map.get("val_post_roc_auc", fold_result["best_val_auc"]),
                        "best_val_auprc": metrics_map.get("val_post_pr_auc", fold_result["best_val_auprc"]),
                        "best_val_mcc": metrics_map.get("val_post_mcc", fold_result["best_val_mcc"]),
                        "best_val_specificity": metrics_map.get(
                            "val_post_specificity", fold_result["best_val_specificity"]
                        ),
                        "best_val_sensitivity": metrics_map.get(
                            "val_post_recall", fold_result["best_val_sensitivity"]
                        ),
                        "decision_threshold": calibration_results.get("decision_threshold", 0.5),
                        "calibration_method": calibration_results.get("calibration_method", "none"),
                        "temperature": calibration_results.get("temperature"),
                        "platt_coefficients": calibration_results.get("platt_coefficients"),
                        "platt_intercept": calibration_results.get("platt_intercept"),
                        "calibration_summary_path": calibration_results.get("calibration_summary_path"),
                    }
                )

            if self.save_models:
                model_path = os.path.join(fold_output_dir, f"best_model_fold_{fold_idx + 1}.pth")
                torch.save(model.state_dict(), model_path)
                fold_result["model_path"] = model_path
                self.fold_models.append(model.state_dict())
                fold_logger.info("Saved best model: %s", model_path)
            else:
                # Even when not saving to disk, keep the best weights in memory for potential ensemble evaluation.
                # Note: this may increase memory usage.
                self.fold_models.append(model.state_dict())
                fold_logger.info("save_models is disabled; keeping best weights in memory.")

            if calibration_results.get("probabilities") is not None:
                fold_predictions = self._build_fold_prediction_payload(fold_idx, calibration_results)
                self.fold_predictions.append(fold_predictions)

                if self.save_predictions:
                    pred_path = os.path.join(fold_output_dir, f"predictions_fold_{fold_idx + 1}.json")
                    with open(pred_path, "w", encoding="utf-8") as file:
                        json.dump(fold_predictions, file, indent=2)
                    fold_result["predictions_path"] = pred_path
                    fold_logger.info("Validation Results Save %s", pred_path)

                if self.detailed_metrics:
                    detailed_metrics = self._calculate_detailed_metrics(fold_predictions)
                    fold_result.update(detailed_metrics)
                    fold_logger.info("Validation details computed.")

            print(
                f"[Fold {fold_idx + 1}] Completed:\n"
                f"  Val accuracy:  {fold_result.get('best_val_acc', 0.0):.4f}\n"
                f"  Val F1:        {fold_result.get('best_val_f1', 0.0):.4f}\n"
                f"  Val precision: {fold_result.get('best_val_precision', 0.0):.4f}\n"
                f"  Val recall:    {fold_result.get('best_val_recall', 0.0):.4f}\n"
                f"  Val AUC:       {fold_result.get('best_val_auc', 0.0):.4f}"
            )
            fold_logger.info(
                "Fold: Accuracy=%.4f | F1=%.4f | Precision=%.4f | Recall=%.4f | AUC=%.4f | MCC=%.4f",
                fold_result.get("best_val_acc", 0.0),
                fold_result.get("best_val_f1", 0.0),
                fold_result.get("best_val_precision", 0.0),
                fold_result.get("best_val_recall", 0.0),
                fold_result.get("best_val_auc", 0.0),
                fold_result.get("best_val_mcc", 0.0),
            )

            return fold_result

        except Exception as exc:  # pylint: disable=broad-except
            import traceback

            error_message = f"Fold {fold_idx + 1} TrainingFailed: {exc}"
            print(error_message)
            print(traceback.format_exc())
            fold_logger.error(error_message, exc_info=True)
            return {
                "fold_idx": fold_idx,
                "error": str(exc),
                "best_val_acc": 0.0,
                "best_val_f1": 0.0,
                "best_val_precision": 0.0,
                "best_val_recall": 0.0,
                "best_val_auc": 0.0,
            }
        finally:
            if simple_logger and hasattr(simple_logger, "close"):
                simple_logger.close()
            self._teardown_fold_logger(fold_logger)
    def _setup_fold_logger(self, fold_output_dir: str, fold_idx: int) -> logging.Logger:
        logger_name = f"kfold.fold_{fold_idx + 1}"
        logger = logging.getLogger(logger_name)
        logger.setLevel(logging.INFO)
        logger.propagate = False

        for handler in list(logger.handlers):
            logger.removeHandler(handler)
            handler.close()

        log_path = os.path.join(fold_output_dir, "fold.log")
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
        file_handler.setFormatter(file_formatter)
        logger.addHandler(file_handler)

        stream_handler = logging.StreamHandler()
        stream_formatter = logging.Formatter(f"[Fold {fold_idx + 1}] %(message)s")
        stream_handler.setFormatter(stream_formatter)
        logger.addHandler(stream_handler)

        return logger
    @staticmethod
    def _teardown_fold_logger(logger: logging.Logger) -> None:
        for handler in list(logger.handlers):
            logger.removeHandler(handler)
            handler.close()
    @staticmethod
    def _inspect_first_batch(loader, fold_logger: logging.Logger) -> None:
        try:
            iterator = iter(loader)
            first_batch = next(iterator)
        except StopIteration:
            fold_logger.warning("TrainingDataLoad, Samples ")
            return
        except Exception as exc:  # pylint: disable=broad-except
            fold_logger.warning(" batch: %s", exc)
            return

        fold_logger.info("TrainingData batch: %s", type(first_batch))
        if isinstance(first_batch, dict):
            keys = list(first_batch.keys())
            fold_logger.info("Batch keys: %s", keys)
            for key, value in first_batch.items():
                if isinstance(value, torch.Tensor):
                    fold_logger.info("  %s -> shape=%s, dtype=%s", key, tuple(value.shape), value.dtype)
        else:
            fold_logger.info("Batch: %d", len(first_batch))
            for idx, item in enumerate(first_batch):
                if isinstance(item, torch.Tensor):
                    fold_logger.info("  Item %d -> shape=%s, dtype=%s", idx, tuple(item.shape), item.dtype)
    def _detach_to_cpu(self, value: Any):
        """Recursively move tensors (and tensor containers) to CPU and convert them to NumPy."""
        if value is None:
            return None
        if isinstance(value, torch.Tensor):
            return value.detach().cpu().numpy()
        if isinstance(value, dict):
            return {key: self._detach_to_cpu(sub_value) for key, sub_value in value.items()}
        if isinstance(value, (list, tuple)):
            return [self._detach_to_cpu(item) for item in value]
        if isinstance(value, np.ndarray):
            return value
        # Keep scalars or non-convertible types unchanged
        return value
    def _move_to_device(self, value: Any):
        if isinstance(value, torch.Tensor):
            return value.to(self.device)
        if isinstance(value, dict):
            return {key: self._move_to_device(sub_value) for key, sub_value in value.items()}
        if isinstance(value, list):
            return [self._move_to_device(item) for item in value]
        if isinstance(value, tuple):
            return tuple(self._move_to_device(item) for item in value)
        return value
    def _build_model_inputs_from_batch(self, batch_dict: Dict[str, Any]) -> Dict[str, Any]:
        inputs: Dict[str, Any] = {}

        seq_block = batch_dict.get("sequence")
        if isinstance(seq_block, dict):
            for key, value in seq_block.items():
                if value is None:
                    continue
                inputs[key] = value
        else:
            for key in ("window_features", "sequence_features"):
                if key in batch_dict and batch_dict[key] is not None:
                    inputs.setdefault("window_features", batch_dict[key])

        for key in (
            "window_features",
            "local_features",
            "global_features",
            "residue_types",
            "position_ids",
            "relative_position_offsets",
            "site_indicator",
            "ptm_type_ids",
        ):
            if key in batch_dict and batch_dict[key] is not None:
                inputs.setdefault(key, batch_dict[key])

        if "structure" in batch_dict and batch_dict["structure"] is not None:
            inputs["structure"] = batch_dict["structure"]
        elif "structure_features" in batch_dict and batch_dict["structure_features"] is not None:
            inputs["structure"] = batch_dict["structure_features"]

        if "positions" in batch_dict and batch_dict["positions"] is not None:
            inputs.setdefault("positions", batch_dict["positions"])

        return inputs
    def _collect_outputs(
        self,
        model,
        data_loader,
        fold_logger: Optional[logging.Logger] = None,
    ) -> Dict[str, np.ndarray]:
        model.eval()
        logits_list: List[float] = []
        prob_list: List[float] = []
        pred_list: List[float] = []
        label_list: List[float] = []
        struct_masked_count_total = 0
        importance_scores_list: List[Any] = []
        
        # Metadata collection
        metadata_list: Dict[str, List[Any]] = {
            "uniprot_id": [],
            "position": [],
            "residue": [],
            "ptm_type": []
        }

        with torch.no_grad():
            for batch_idx, batch in enumerate(data_loader):
                try:
                    processed = self._process_batch(model, batch)
                    if processed is None:
                        message = f"Fold batch {batch_idx}:, Skip"
                        if fold_logger:
                            fold_logger.warning(message)
                        else:
                            print(message)
                        continue

                    if isinstance(processed, (tuple, list)):
                        logits, probabilities, predictions, labels = processed[:4]
                        # Handle new return format [logits, probs, preds, labels, struct_masked_count, importance_scores(optional)]
                        struct_masked_count = 0
                        importance_scores = None
                        
                        if len(processed) > 4:
                            if isinstance(processed[4], (int, float)):
                                struct_masked_count = processed[4]
                                if len(processed) > 5:
                                    importance_scores = processed[5]
                            else:
                                # Legacy fallback: element 4 is importance_scores
                                importance_scores = processed[4]
                                
                        struct_masked_count_total += struct_masked_count
                    else:
                        logits, probabilities, predictions, labels = processed
                        importance_scores = None
                        
                    logits_list.extend(logits.cpu().numpy().reshape(-1).tolist())
                    prob_list.extend(probabilities.cpu().numpy().reshape(-1).tolist())
                    pred_list.extend(predictions.cpu().numpy().reshape(-1).tolist())
                    label_list.extend(labels.cpu().numpy().reshape(-1).tolist())
                    
                    # Extract metadata if available in batch
                    if isinstance(batch, dict):
                        for key in metadata_list.keys():
                            val = batch.get(key)
                            if val is not None:
                                if isinstance(val, torch.Tensor):
                                    metadata_list[key].extend(val.cpu().numpy().tolist())
                                elif isinstance(val, (list, np.ndarray)):
                                    metadata_list[key].extend(list(val))
                                else:
                                    # Fallback for single values repeated for batch size
                                    batch_size = len(labels)
                                    metadata_list[key].extend([val] * batch_size)

                    if importance_scores is not None:
                        importance_scores_list.append(self._detach_to_cpu(importance_scores))
                except Exception as exc:  # pylint: disable=broad-except
                    message = f" batch: {exc}"
                    if fold_logger:
                        fold_logger.error(message, exc_info=True)
                    else:
                        print(message)
                    continue

        if struct_masked_count_total > 0:
            msg = f" {int(struct_masked_count_total)} Samples ()"
            if fold_logger:
                fold_logger.info(msg)
            else:
                print(msg)

        results = {
            "logits": np.array(logits_list, dtype=np.float64),
            "probabilities": np.array(prob_list, dtype=np.float64),
            "predictions": np.array(pred_list, dtype=np.float64),
            "labels": np.array(label_list, dtype=np.float64),
            "struct_masked_count": struct_masked_count_total,
        }
        
        # Add metadata to results if collected
        for key, vals in metadata_list.items():
            if vals and len(vals) == len(label_list):
                results[key] = vals
                
        if importance_scores_list:
            results["importance_scores"] = importance_scores_list
        return results
    def _process_batch(self, model, batch):
        # Enhanced model type detection
        model_name = model.__class__.__name__
        is_dual_branch = "DualBranchFusionPredictor" in model_name or (hasattr(model, "sequence_tower") and hasattr(model, "gating"))
        is_acetylation_predictor = "AcetylationPredictor" in model_name

        if isinstance(batch, dict):
            batch_device = self._move_to_device(batch)
            labels = batch_device.get("labels", batch_device.get("label"))
            if labels is None:
                return None
            if not isinstance(labels, torch.Tensor):
                labels = torch.as_tensor(labels, device=self.device, dtype=torch.float32)
            else:
                labels = labels.to(self.device)
            if labels.dim() > 1 and labels.size(-1) == 1:
                labels = labels.view(-1)
            elif labels.dim() == 0:
                labels = labels.unsqueeze(0)
            batch_device["label"] = labels

            if is_dual_branch:
                # DualBranchFusionPredictor expects the full batch dict and handles sequence/structure internally.
                outputs = model(batch_device)
            elif is_acetylation_predictor:
                # AcetylationPredictor can also consume the batch dict directly (as seq_data).
                # This ensures it can extract required features (e.g., ptm_type_ids, position_ids) and supports kwargs.
                try:
                    outputs = model(batch_device)
                except TypeError:
                    # If direct invocation fails, fall back to building kwargs inputs
                    inputs = self._build_model_inputs_from_batch(batch_device)
                    if not inputs:
                        return None
                    outputs = model(**inputs)
            else:
                # Generic model handling
                inputs = self._build_model_inputs_from_batch(batch_device)
                if not inputs:
                    return None
                if hasattr(model, "get_fused_features"):
                    full_batch = {
                        "sequence": {
                            "window_features": inputs.get("window_features"),
                            "local_features": inputs.get("local_features"),
                            "global_features": inputs.get("global_features"),
                        },
                        "structure": inputs.get("structure"),
                        "label": labels,
                    }
                    # Ensure window_features exists
                    if full_batch["sequence"]["window_features"] is None:
                        # Try other possible sequence feature keys from inputs
                        if "sequence_features" in inputs:
                            full_batch["sequence"]["window_features"] = inputs["sequence_features"]
                        else:
                            return None
                            
                    fused_features = model.get_fused_features(full_batch)
                    outputs = model.classifier(fused_features)
                else:
                    outputs = model(**inputs)
        else:
            inputs, labels = batch
            inputs = self._move_to_device(inputs)
            if not isinstance(labels, torch.Tensor):
                labels = torch.as_tensor(labels, device=self.device, dtype=torch.float32)
            else:
                labels = labels.to(self.device)
            if isinstance(inputs, dict):
                outputs = model(**inputs)
            else:
                outputs = model(inputs)

        importance_scores = None
        if isinstance(outputs, (tuple, list)):
            logits = outputs[0]
            if len(outputs) > 1:
                # Handle (logits, importance_scores, aux_outputs) or (logits, importance_scores)
                importance_scores = outputs[1]
                # If there are 3 outputs, the 3rd one is usually auxiliary outputs which we don't need for validation metrics
        elif hasattr(outputs, "logits"):
            logits = outputs.logits
        elif isinstance(outputs, dict):
            if "logits" in outputs:
                logits = outputs["logits"]
            elif "predicted_outcome" in outputs:
                logits = outputs["predicted_outcome"]
            else:
                first_key = next(iter(outputs))
                logits = outputs[first_key]
        else:
            logits = outputs

        if logits.dim() == 2 and logits.size(-1) == 2:
            logits = logits[:, 0]
        elif logits.dim() > 1 and logits.size(-1) == 1:
            logits = logits.squeeze(-1)

        # [Fix] Handle NaNs in logits
        if torch.isnan(logits).any():
             logits = torch.nan_to_num(logits, nan=0.0)

        probabilities = torch.sigmoid(logits)
        
        # [Fix] Handle NaNs in probabilities
        if torch.isnan(probabilities).any():
             probabilities = torch.nan_to_num(probabilities, nan=0.0)

        predictions = (probabilities > 0.5).float()

        struct_masked_count = 0
        if isinstance(outputs, dict) and "struct_masked_count" in outputs:
            val = outputs["struct_masked_count"]
            if isinstance(val, torch.Tensor):
                struct_masked_count = val.item()
            else:
                struct_masked_count = val

        result = [logits.detach(), probabilities.detach(), predictions.detach(), labels.detach(), struct_masked_count]
        if importance_scores is not None:
            result.append(importance_scores)
        return tuple(result)
