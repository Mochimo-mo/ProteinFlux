"""KFoldReportingMixin implementation for the K-fold validation workflow."""

from __future__ import annotations

import copy
import json
import logging
import os

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    auc,
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)

from utils.data_utils import DataManager

try:
    import matplotlib.font_manager as fm
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:  # pragma: no cover - plotting is optional
    HAS_MATPLOTLIB = False
    fm = None
    plt = None

LOGGER = logging.getLogger(__name__)


class KFoldReportingMixin:
    def _synchronize_critical_config_flags(self, fold_config: Dict[str, Any]):
        critical_keys = [
            "use_early_stopping",
            "early_stopping_patience",
            "early_stopping_min_delta",
            "early_stopping_monitor",
            "early_stopping_mode",
            "restore_best_weights",
            "adaptive_dropout",
            "dropout_schedule",
            "input_dropout",
            "hidden_dropout",
            "output_dropout",
            "dropout",
            "use_reinforcement",
            "use_moe",
            "integration_method",
            "use_interpretability",
            "use_precomputed_features",
        ]

        for key in critical_keys:
            if key not in fold_config and key in self.config:
                fold_config[key] = self.config[key]
    def _create_fold_config(self, fold_idx: int, fold_output_dir: str) -> Dict[str, Any]:
        non_serializable_keys = {"tensorboard_writer", "logger"}

        fold_config: Dict[str, Any] = {}
        for key, value in self.config.items():
            if key in non_serializable_keys:
                continue
            try:
                if isinstance(value, (str, int, float, bool, list, tuple, type(None))):
                    fold_config[key] = value
                elif isinstance(value, dict):
                    fold_config[key] = self._copy_dict_safely(value)
                else:
                    fold_config[key] = copy.copy(value)
            except Exception as exc:  # pylint: disable=broad-except
                LOGGER.warning(" Config %s: %s", key, exc)

        fold_config["output_dir"] = fold_output_dir
        fold_config["fold_idx"] = fold_idx
        return fold_config
    def _copy_dict_safely(self, data: Dict[str, Any]) -> Dict[str, Any]:
        result: Dict[str, Any] = {}
        for key, value in data.items():
            try:
                if isinstance(value, (str, int, float, bool, list, tuple, type(None))):
                    result[key] = value
                elif isinstance(value, dict):
                    result[key] = self._copy_dict_safely(value)
                else:
                    result[key] = copy.copy(value)
            except Exception as exc:  # pylint: disable=broad-except
                LOGGER.warning(" %s: %s", key, exc)
        return result
    def _calculate_detailed_metrics(self, predictions_data: Dict[str, List]) -> Dict[str, float]:
        y_true = np.array(predictions_data["labels"])
        y_pred = np.array(predictions_data["predictions"])
        y_prob = np.array(predictions_data["probabilities"])

        accuracy = accuracy_score(y_true, y_pred)
        precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)

        try:
            if y_prob.ndim == 2 and y_prob.shape[1] == 2:
                auc = roc_auc_score(y_true, y_prob[:, 1])
            else:
                auc = roc_auc_score(y_true, y_prob)
        except Exception:  # pylint: disable=broad-except
            auc = 0.0

        cm = confusion_matrix(y_true, y_pred)
        tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0

        return {
            "detailed_accuracy": float(accuracy),
            "detailed_precision": float(precision),
            "detailed_recall": float(recall),
            "detailed_f1": float(f1),
            "detailed_auc": float(auc),
            "detailed_specificity": float(specificity),
            "detailed_sensitivity": float(sensitivity),
            "detailed_tp": int(tp),
            "detailed_tn": int(tn),
            "detailed_fp": int(fp),
            "detailed_fn": int(fn),
        }
    def _plot_kfold_curves(self) -> None:
        if not HAS_MATPLOTLIB:
            LOGGER.warning("Matplotlib,SkipK-Fold ")
            return
        if not self.fold_predictions:
            return

        valid_records: List[Tuple[int, np.ndarray, np.ndarray]] = []
        for record in self.fold_predictions:
            y_true = np.array(record.get("labels", []), dtype=np.int32)
            y_prob = np.array(record.get("probabilities", []), dtype=np.float64)
            if y_true.size == 0 or np.unique(y_true).size < 2:
                LOGGER.warning("Fold %s ROC/PR, Skip", record.get("fold_idx", "?"))
                continue
            if y_prob.shape[0] != y_true.shape[0]:
                LOGGER.warning("Fold %s Labels, Skip ", record.get("fold_idx", "?"))
                continue
            valid_records.append((int(record.get("fold_idx", 0)), y_true, y_prob))

        if not valid_records:
            LOGGER.warning(" K-Fold ")
            return

        style = {
            "colors": [
                (227 / 255, 141 / 255, 179 / 255),  # pink
                (78 / 255, 172 / 255, 151 / 255),   # teal-green
                (251 / 255, 184 / 255, 142 / 255),  # orange
                (56 / 255, 134 / 255, 194 / 255),   # blue
                (134 / 255, 198 / 255, 184 / 255),  # light green
            ],
            "figsize": (18, 8),
            "dpi": 400,
            "linewidths": {
                "plot_line": 3.4,
                "border": 2.2,
                "tick": 1.8,
                "dash": 1.4,
            },
            "fontsize": {
                "label": 36,
                "title": 36,
                "tick": 20,
                "legend": 22,
            },
        }

        arial_path = "/usr/share/fonts/truetype/msttcorefonts/Arial.ttf"
        if fm is not None and os.path.exists(arial_path):
            fm.fontManager.addfont(arial_path)
            plt.rcParams["font.family"] = ["Arial", "Liberation Sans", "DejaVu Sans", "sans-serif"]
            plt.rcParams["font.sans-serif"] = ["Arial", "Liberation Sans", "DejaVu Sans"]
        else:
            plt.rcParams["font.family"] = ["Liberation Sans", "DejaVu Sans", "sans-serif"]

        plt.rcParams["axes.linewidth"] = style["linewidths"]["border"]
        plt.rcParams["xtick.major.width"] = style["linewidths"]["tick"]
        plt.rcParams["ytick.major.width"] = style["linewidths"]["tick"]
        plt.rcParams["xtick.direction"] = "out"
        plt.rcParams["ytick.direction"] = "out"

        roc_curves: List[Tuple[int, np.ndarray, np.ndarray, float]] = []
        pr_curves: List[Tuple[int, np.ndarray, np.ndarray, float]] = []
        all_labels: List[np.ndarray] = []

        for fold_idx, y_true, y_prob in valid_records:
            fpr, tpr, _ = roc_curve(y_true, y_prob)
            roc_curves.append((fold_idx, fpr, tpr, roc_auc_score(y_true, y_prob)))

            precision, recall, _ = precision_recall_curve(y_true, y_prob)
            pr_curves.append((fold_idx, recall, precision, average_precision_score(y_true, y_prob)))
            all_labels.append(y_true)

        export_defs = {
            "pdf": {"ext": "pdf", "dpi": 400},
            "png": {"ext": "png", "dpi": 400},
            "svg": {"ext": "svg", "dpi": None},
        }

        def save_figure(fig, base_name: str) -> Dict[str, str]:
            paths: Dict[str, str] = {}
            for fmt, params in export_defs.items():
                ext = params["ext"]
                dpi = params["dpi"]
                path = os.path.join(self.kfold_dir, f"{base_name}.{ext}")
                save_kwargs = {"format": ext, "bbox_inches": "tight"}
                if dpi is not None:
                    save_kwargs["dpi"] = dpi
                fig.savefig(path, **save_kwargs)
                paths[fmt] = path
            return paths

        self.kfold_curve_exports = {}

        # Combined figure
        fig_combined, (roc_ax, pr_ax) = plt.subplots(1, 2, figsize=style["figsize"], dpi=style["dpi"])
        for idx, (fold_idx, fpr, tpr, roc_auc) in enumerate(roc_curves):
            color = style["colors"][idx % len(style["colors"])]
            roc_ax.plot(
                fpr,
                tpr,
                color=color,
                linewidth=style["linewidths"]["plot_line"],
                label=f"Fold {fold_idx + 1} (AUC={roc_auc:.4f})",
            )

        roc_ax.plot(
            [0, 1],
            [0, 1],
            linestyle="--",
            color="gray",
            linewidth=style["linewidths"]["dash"],
            label="Chance",
        )
        roc_ax.set_xlim(0.0, 1.0)
        roc_ax.set_ylim(0.0, 1.05)
        roc_ax.set_xlabel("False Positive Rate", fontsize=style["fontsize"]["label"], fontname="Arial")
        roc_ax.set_ylabel("True Positive Rate", fontsize=style["fontsize"]["label"], fontname="Arial")
        roc_ax.set_title("K-Fold ROC Curves", fontsize=style["fontsize"]["title"], fontweight="normal", pad=10)
        roc_ax.grid(True, alpha=0.22)
        roc_ax.legend(loc="lower right", fontsize=style["fontsize"]["legend"], frameon=False)

        labels_concat = np.concatenate(all_labels) if all_labels else np.array([], dtype=np.int32)
        baseline_value = float(np.mean(labels_concat)) if labels_concat.size > 0 else 0.0
        for idx, (fold_idx, recall, precision, pr_auc) in enumerate(pr_curves):
            color = style["colors"][idx % len(style["colors"])]
            pr_ax.plot(
                recall,
                precision,
                color=color,
                linewidth=style["linewidths"]["plot_line"],
                label=f"Fold {fold_idx + 1} (AUC={pr_auc:.4f})",
            )

        if baseline_value > 0:
            pr_ax.hlines(
                y=baseline_value,
                xmin=0,
                xmax=1,
                colors="gray",
                linestyles="--",
                linewidth=style["linewidths"]["dash"],
                label="Baseline",
            )
        pr_ax.set_xlim(0.0, 1.0)
        pr_ax.set_ylim(0.0, 1.05)
        pr_ax.set_xlabel("Recall", fontsize=style["fontsize"]["label"], fontname="Arial")
        pr_ax.set_ylabel("Precision", fontsize=style["fontsize"]["label"], fontname="Arial")
        pr_ax.set_title("K-Fold Precision-Recall Curves", fontsize=style["fontsize"]["title"], fontweight="normal", pad=10)
        pr_ax.grid(True, alpha=0.22)
        pr_ax.legend(loc="lower left", fontsize=style["fontsize"]["legend"], frameon=False)

        for ax in (roc_ax, pr_ax):
            ax.tick_params(axis="both", labelsize=style["fontsize"]["tick"], length=7)
            for spine in ax.spines.values():
                spine.set_linewidth(style["linewidths"]["border"])

        fig_combined.tight_layout()
        combined_paths = save_figure(fig_combined, "kfold_roc_pr_curves")
        plt.close(fig_combined)
        self.kfold_curve_exports["combined"] = combined_paths

        # Standalone ROC figure
        fig_roc, roc_only_ax = plt.subplots(figsize=(9, 8), dpi=style["dpi"])
        for idx, (fold_idx, fpr, tpr, roc_auc) in enumerate(roc_curves):
            color = style["colors"][idx % len(style["colors"])]
            roc_only_ax.plot(
                fpr,
                tpr,
                color=color,
                linewidth=style["linewidths"]["plot_line"],
                label=f"Fold {fold_idx + 1} (AUC={roc_auc:.4f})",
            )
        roc_only_ax.plot(
            [0, 1],
            [0, 1],
            linestyle="--",
            color="gray",
            linewidth=style["linewidths"]["dash"],
            label="Chance",
        )
        roc_only_ax.set_title("K-Fold ROC Curves", fontsize=style["fontsize"]["title"], fontweight="bold", pad=10)
        roc_only_ax.set_xlabel("False Positive Rate", fontsize=style["fontsize"]["label"], fontname="Arial")
        roc_only_ax.set_ylabel("True Positive Rate", fontsize=style["fontsize"]["label"], fontname="Arial")
        roc_only_ax.set_xlim(0.0, 1.0)
        roc_only_ax.set_ylim(0.0, 1.05)
        roc_only_ax.grid(True, alpha=0.22)
        roc_only_ax.legend(loc="lower right", fontsize=style["fontsize"]["legend"], frameon=False)
        roc_only_ax.tick_params(axis="both", labelsize=style["fontsize"]["tick"], length=7)
        for spine in roc_only_ax.spines.values():
            spine.set_linewidth(style["linewidths"]["border"])
        fig_roc.tight_layout()
        roc_paths = save_figure(fig_roc, "kfold_roc_curves")
        plt.close(fig_roc)
        self.kfold_curve_exports["roc"] = roc_paths

        # Standalone PR figure
        fig_pr, pr_only_ax = plt.subplots(figsize=(9, 8), dpi=style["dpi"])
        for idx, (fold_idx, recall, precision, pr_auc) in enumerate(pr_curves):
            color = style["colors"][idx % len(style["colors"])]
            pr_only_ax.plot(
                recall,
                precision,
                color=color,
                linewidth=style["linewidths"]["plot_line"],
                label=f"Fold {fold_idx + 1} (AUC={pr_auc:.4f})",
            )
        if baseline_value > 0:
            pr_only_ax.hlines(
                y=baseline_value,
                xmin=0,
                xmax=1,
                colors="gray",
                linestyles="--",
                linewidth=style["linewidths"]["dash"],
                label="Baseline",
            )
        pr_only_ax.set_title("K-Fold Precision-Recall Curves", fontsize=style["fontsize"]["title"], fontweight="bold", pad=10)
        pr_only_ax.set_xlabel("Recall", fontsize=style["fontsize"]["label"], fontname="Arial")
        pr_only_ax.set_ylabel("Precision", fontsize=style["fontsize"]["label"], fontname="Arial")
        pr_only_ax.set_xlim(0.0, 1.0)
        pr_only_ax.set_ylim(0.0, 1.05)
        pr_only_ax.grid(True, alpha=0.22)
        pr_only_ax.legend(loc="lower left", fontsize=style["fontsize"]["legend"], frameon=False)
        pr_only_ax.tick_params(axis="both", labelsize=style["fontsize"]["tick"], length=7)
        for spine in pr_only_ax.spines.values():
            spine.set_linewidth(style["linewidths"]["border"])
        fig_pr.tight_layout()
        pr_paths = save_figure(fig_pr, "kfold_pr_curves")
        plt.close(fig_pr)
        self.kfold_curve_exports["pr"] = pr_paths

        self.kfold_curve_path = combined_paths.get("pdf")

        print("K-Fold ROC/PR Completed:")
        for key, paths in self.kfold_curve_exports.items():
            for fmt, path in paths.items():
                print(f"  {key} ({fmt.upper()}): {path}")
    def run_kfold_validation(self, data_manager: DataManager) -> Dict[str, Any]:
        print(f"\n{'=' * 80}")
        print(f"Start {self.k_splits}-fold Cross-validation")
        print(f"{'=' * 80}")

        splits = self.prepare_kfold_splits(data_manager)

        for fold_idx, (train_idx, val_idx) in enumerate(splits):
            train_loader, val_loader = data_manager.create_kfold_loaders(train_idx, val_idx)
            fold_result = self.train_single_fold(fold_idx, train_loader, val_loader, data_manager)
            self.fold_results.append(fold_result)

            fold_result_path = os.path.join(self.kfold_dir, f"fold_{fold_idx + 1}_results.json")
            with open(fold_result_path, "w", encoding="utf-8") as file:
                json.dump(fold_result, file, indent=2)

        overall_results = self._calculate_overall_statistics()
        self._plot_kfold_curves()
        if self.kfold_curve_path:
            overall_results["kfold_curve_pdf"] = self.kfold_curve_path
        if self.kfold_curve_exports:
            overall_results["kfold_curve_exports"] = self.kfold_curve_exports
        self._save_kfold_results(overall_results)
        self._print_kfold_summary(overall_results)
        return overall_results
    def _calculate_overall_statistics(self) -> Dict[str, Any]:
        valid_results = [result for result in self.fold_results if "error" not in result]
        if not valid_results:
            return {"error": "All folds failed", "valid_folds": 0}

        metrics = [
            "best_val_acc",
            "best_val_f1",
            "best_val_precision",
            "best_val_recall",
            "best_val_auc",
            "best_val_auprc",
            "best_val_mcc",
            "best_val_specificity",
            "best_val_sensitivity",
        ]

        statistics: Dict[str, Any] = {}
        for metric in metrics:
            values = [float(result.get(metric, 0.0)) for result in valid_results]
            if values:
                statistics[f"{metric}_mean"] = float(np.mean(values))
                statistics[f"{metric}_std"] = float(np.std(values))
                statistics[f"{metric}_min"] = float(np.min(values))
                statistics[f"{metric}_max"] = float(np.max(values))
                statistics[f"{metric}_median"] = float(np.median(values))
            else:
                statistics[f"{metric}_mean"] = 0.0
                statistics[f"{metric}_std"] = 0.0
                statistics[f"{metric}_min"] = 0.0
                statistics[f"{metric}_max"] = 0.0
                statistics[f"{metric}_median"] = 0.0

        statistics.update(
            {
                "total_folds": self.k_splits,
                "valid_folds": len(valid_results),
                "failed_folds": self.k_splits - len(valid_results),
                "fold_results": self.fold_results,
                "fold_calibration_params": self.fold_calibration_params,
                "kfold_config": {
                    "k_splits": self.k_splits,
                    "stratified": self.stratified,
                    "shuffle": self.shuffle,
                    "random_state": self.random_state,
                },
            }
        )

        return statistics
    def _save_kfold_results(self, overall_results: Dict[str, Any]):
        results_path = os.path.join(self.kfold_dir, "kfold_overall_results.json")
        serializable_results = copy.deepcopy(overall_results)

        if "fold_results" in serializable_results:
            for fold_result in serializable_results["fold_results"]:
                if isinstance(fold_result, dict):
                    for key in list(fold_result.keys()):
                        if isinstance(fold_result[key], (np.generic,)):
                            fold_result[key] = float(fold_result[key])

        with open(results_path, "w", encoding="utf-8") as file:
            json.dump(serializable_results, file, indent=2)

        self._save_results_summary_csv(overall_results)
        print(f"Saved K-fold results directory: {self.kfold_dir}")
    def _save_results_summary_csv(self, overall_results: Dict[str, Any]):
        fold_rows = []
        for idx, result in enumerate(overall_results.get("fold_results", [])):
            if "error" in result:
                continue
            fold_rows.append(
                {
                    "Fold": idx + 1,
                    "Accuracy": result.get("best_val_acc", 0.0),
                    "F1_Score": result.get("best_val_f1", 0.0),
                    "Precision": result.get("best_val_precision", 0.0),
                    "Recall": result.get("best_val_recall", 0.0),
                    "AUC": result.get("best_val_auc", 0.0),
                    "PR_AUC": result.get("best_val_auprc", 0.0),
                    "Best_Epoch": result.get("best_epoch", 0),
                    "Training_Time": result.get("training_time", 0.0),
                }
            )

        if fold_rows:
            df = pd.DataFrame(fold_rows)

            mean_row = {
                "Fold": "Mean",
                "Accuracy": overall_results.get("best_val_acc_mean", 0.0),
                "F1_Score": overall_results.get("best_val_f1_mean", 0.0),
                "Precision": overall_results.get("best_val_precision_mean", 0.0),
                "Recall": overall_results.get("best_val_recall_mean", 0.0),
                "AUC": overall_results.get("best_val_auc_mean", 0.0),
                "PR_AUC": overall_results.get("best_val_auprc_mean", 0.0),
                "Best_Epoch": "-",
                "Training_Time": "-",
            }

            std_row = {
                "Fold": "Std",
                "Accuracy": overall_results.get("best_val_acc_std", 0.0),
                "F1_Score": overall_results.get("best_val_f1_std", 0.0),
                "Precision": overall_results.get("best_val_precision_std", 0.0),
                "Recall": overall_results.get("best_val_recall_std", 0.0),
                "AUC": overall_results.get("best_val_auc_std", 0.0),
                "PR_AUC": overall_results.get("best_val_auprc_std", 0.0),
                "Best_Epoch": "-",
                "Training_Time": "-",
            }

            df = pd.concat([df, pd.DataFrame([mean_row, std_row])], ignore_index=True)

            csv_path = os.path.join(self.kfold_dir, "kfold_results_summary.csv")
            df.to_csv(csv_path, index=False, float_format="%.4f")
            print(f"Saved results summary: {csv_path}")
    def _print_kfold_summary(self, overall_results: Dict[str, Any]):
        print(f"\n{'=' * 80}")
        print(f"{self.k_splits}-Fold Cross-validation summary")
        print(f"{'=' * 80}")

        if overall_results.get("valid_folds", 0) == 0:
            print("All folds failed.")
            return

        valid_folds = overall_results.get("valid_folds", 0)
        failed_folds = overall_results.get("failed_folds", 0)

        print(f"Completed folds: {valid_folds}/{self.k_splits}")
        if failed_folds > 0:
            print(f"Failed folds: {failed_folds}")

        print(f"\nSummary statistics ({valid_folds} folds):")
        print("-" * 60)
        metrics = [
            ("Accuracy", "best_val_acc"),
            ("F1", "best_val_f1"),
            ("Precision", "best_val_precision"),
            ("Recall", "best_val_recall"),
            ("AUC", "best_val_auc"),
            ("PR-AUC", "best_val_auprc"),
            ("MCC", "best_val_mcc"),
            ("Specificity", "best_val_specificity"),
            ("Sensitivity", "best_val_sensitivity"),
        ]

        for metric_name, metric_key in metrics:
            mean_val = overall_results.get(f"{metric_key}_mean", 0.0)
            std_val = overall_results.get(f"{metric_key}_std", 0.0)
            min_val = overall_results.get(f"{metric_key}_min", 0.0)
            max_val = overall_results.get(f"{metric_key}_max", 0.0)
            print(
                f"{metric_name:>10}: {mean_val:.4f} ± {std_val:.4f} (min: {min_val:.4f}, max: {max_val:.4f})"
            )

        print("\nPer-fold results:")
        print("-" * 120)
        print(
            f"{'Fold':>6} {'Accuracy':>10} {'F1':>10} {'Precision':>10} {'Recall':>10} "
            f"{'AUC':>10} {'PR-AUC':>10} {'MCC':>10} {'Specificity':>12} {'Sensitivity':>12}"
        )
        print("-" * 120)
        for idx, result in enumerate(overall_results.get("fold_results", [])):
            if "error" not in result:
                print(
                    f"{idx + 1:>6} {result.get('best_val_acc', 0.0):>10.4f} {result.get('best_val_f1', 0.0):>10.4f} "
                    f"{result.get('best_val_precision', 0.0):>10.4f} {result.get('best_val_recall', 0.0):>10.4f} "
                    f"{result.get('best_val_auc', 0.0):>10.4f} {result.get('best_val_auprc', 0.0):>10.4f} "
                    f"{result.get('best_val_mcc', 0.0):>10.4f} {result.get('best_val_specificity', 0.0):>12.4f} "
                    f"{result.get('best_val_sensitivity', 0.0):>12.4f}"
                )
            else:
                print(f"{idx + 1:>6} {'FAILED':>10}")
        print("-" * 120)
        curve_exports = overall_results.get("kfold_curve_exports")
        if curve_exports:
            print("ROC/PR:")
            for key, paths in curve_exports.items():
                for fmt, path in paths.items():
                    print(f"  {key} ({fmt.upper()}): {path}")
        elif overall_results.get("kfold_curve_pdf"):
            print(f"ROC/PR PDF: {overall_results['kfold_curve_pdf']}")
        print(f"{'=' * 80}")
