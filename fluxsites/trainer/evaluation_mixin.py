import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, precision_recall_curve, auc
from utils.metrics import calculate_metrics
# Optional import: plotting dependencies
try:
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    plt = None
else:
    try:
        plt.style.use('seaborn-v0_8-whitegrid')
    except Exception:
        try:
            plt.style.use('ggplot')
        except Exception:
            pass


class TrainingEvaluationMixin:
    """Evaluation, reporting and export mixin for :class:`EnhancedPTMsTrainer`."""

    def evaluate(self):
        """Evaluate model performance on the configured test split."""
        self.logger.info("=" * 80)
        self.logger.info("Starting model evaluation")
        self.logger.info("=" * 80)

        try:
            # Evaluate on the test set
            test_metrics = self._evaluate_on_dataset(self.test_loader, "Test Set")
            self.last_test_metrics = test_metrics

            # Save evaluation results
            eval_results = {
                'test_metrics': test_metrics,
                'model_config': {
                    'use_reinforcement': self.config.get('use_reinforcement', False),
                    'use_moe': self.config.get('use_moe', False),
                    'integration_method': self.config.get('integration_method', 'serial')
                },
                'post_processing': {
                    'calibration_method': self.calibration_method,
                    'temperature': self.temperature if self.calibration_method == 'temperature' else None,
                    'platt_coefficients': self.platt_model.coef_.tolist() if self.calibration_method == 'platt' and self.platt_model is not None else None,
                    'platt_intercept': self.platt_model.intercept_.tolist() if self.calibration_method == 'platt' and self.platt_model is not None else None,
                    'decision_threshold': self.decision_threshold
                }
            }

            eval_path = self.output_dir / 'evaluation_results.json'
            with open(eval_path, 'w') as f:
                json.dump(eval_results, f, indent=2)

            self.logger.info(f"Evaluation results saved to: {eval_path}")

            return test_metrics

        except Exception as e:
            self.logger.error(f"Error occurred during evaluation: {str(e)}")
            import traceback
            self.logger.error(traceback.format_exc())
            self.last_test_metrics = None
            return None

    @staticmethod
    def _make_ascii_slug(text: str, default: str = 'dataset') -> str:
        """Convert arbitrary text into an ASCII-safe slug."""
        base = str(text or '').strip().lower()
        if not base:
            base = default

        slug = ''.join(ch if ch.isascii() and ch.isalnum() else '_' for ch in base)
        while '__' in slug:
            slug = slug.replace('__', '_')
        slug = slug.strip('_')
        if not slug:
            slug = default
        return slug

    @classmethod
    def _sanitize_metrics_prefix(cls, dataset_name: str) -> str:
        """Return a metrics prefix ending with underscore using ASCII characters only."""
        slug = cls._make_ascii_slug(dataset_name, default='dataset')
        if not slug.endswith('_'):
            slug = f"{slug}_"
        return slug

    def _plot_roc_pr_curves(self, labels, probabilities, dataset_name, aux_seq_probs=None, aux_struct_probs=None):
        """Create polished ROC and PR curve visualizations and save them to disk."""
        if not HAS_MATPLOTLIB:
            self.logger.warning("Matplotlib is not available; skipping ROC/PR plotting")
            return None

        if labels is None or len(labels) == 0:
            self.logger.warning("No labels provided for plotting; skipping ROC/PR plotting")
            return None

        labels_np = np.asarray(labels, dtype=np.int32)
        probs_np = np.asarray(probabilities, dtype=np.float64)

        if len(np.unique(labels_np)) < 2:
            self.logger.warning("ROC/PR plotting skipped because labels contain a single class")
            return None

        # Calculate main metrics
        fpr, tpr, _ = roc_curve(labels_np, probs_np)
        precision, recall, _ = precision_recall_curve(labels_np, probs_np)
        roc_auc = auc(fpr, tpr) if len(fpr) > 1 else float("nan")
        pr_auc = auc(recall, precision) if len(recall) > 1 else float("nan")

        # Calculate sequence branch metrics if available
        seq_fpr, seq_tpr, seq_roc_auc = None, None, None
        seq_precision, seq_recall, seq_pr_auc = None, None, None
        if aux_seq_probs is not None:
            seq_probs_np = np.asarray(aux_seq_probs, dtype=np.float64)
            seq_fpr, seq_tpr, _ = roc_curve(labels_np, seq_probs_np)
            seq_roc_auc = auc(seq_fpr, seq_tpr) if len(seq_fpr) > 1 else float("nan")
            seq_precision, seq_recall, _ = precision_recall_curve(labels_np, seq_probs_np)
            seq_pr_auc = auc(seq_recall, seq_precision) if len(seq_recall) > 1 else float("nan")

        # Calculate structure branch metrics if available
        struct_fpr, struct_tpr, struct_roc_auc = None, None, None
        struct_precision, struct_recall, struct_pr_auc = None, None, None
        if aux_struct_probs is not None:
            struct_probs_np = np.asarray(aux_struct_probs, dtype=np.float64)
            struct_fpr, struct_tpr, _ = roc_curve(labels_np, struct_probs_np)
            struct_roc_auc = auc(struct_fpr, struct_tpr) if len(struct_fpr) > 1 else float("nan")
            struct_precision, struct_recall, _ = precision_recall_curve(labels_np, struct_probs_np)
            struct_pr_auc = auc(struct_recall, struct_precision) if len(struct_recall) > 1 else float("nan")

        slug_ascii = self._make_ascii_slug(dataset_name, default='dataset')
        roc_path = self.output_dir / f"{slug_ascii}_roc_curve.png"
        pr_path = self.output_dir / f"{slug_ascii}_pr_curve.png"

        display_name = dataset_name or 'Dataset'

        # ROC curve
        fig, ax = plt.subplots(figsize=(8, 7))
        ax.plot(fpr, tpr, color='#2a9d8f', lw=2.5, label=f'Combined (AUC = {roc_auc:.4f})')
        
        if seq_fpr is not None:
            ax.plot(seq_fpr, seq_tpr, color='#e76f51', lw=2.0, linestyle='--', label=f'Sequence (AUC = {seq_roc_auc:.4f})')
            
        if struct_fpr is not None:
            ax.plot(struct_fpr, struct_tpr, color='#264653', lw=2.0, linestyle=':', label=f'Structure (AUC = {struct_roc_auc:.4f})')

        ax.plot([0, 1], [0, 1], linestyle='--', color='#8d99ae', lw=1.5, label='Chance Level')
        ax.set_xlabel('False Positive Rate', fontsize=12)
        ax.set_ylabel('True Positive Rate', fontsize=12)
        ax.set_title(f'ROC Curve Comparison', fontsize=14, fontweight='bold')
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.05)
        ax.grid(alpha=0.25)
        ax.set_facecolor('#f8f9fb')
        ax.legend(frameon=False, fontsize=11, loc='lower right')
        fig.tight_layout()
        fig.savefig(roc_path, dpi=320)
        plt.close(fig)

        # Precision-Recall curve
        fig, ax = plt.subplots(figsize=(8, 7))
        ax.plot(recall, precision, color='#264653', lw=2.5, label=f'Combined (AUC = {pr_auc:.4f})')
        
        if seq_precision is not None:
            ax.plot(seq_recall, seq_precision, color='#e76f51', lw=2.0, linestyle='--', label=f'Sequence (AUC = {seq_pr_auc:.4f})')
            
        if struct_precision is not None:
            ax.plot(struct_recall, struct_precision, color='#2a9d8f', lw=2.0, linestyle=':', label=f'Structure (AUC = {struct_pr_auc:.4f})')

        baseline = labels_np.mean()
        ax.hlines(baseline, 0, 1, colors='#8d99ae', linestyles='--', lw=1.5, label=f'Baseline = {baseline:.4f}')
        ax.set_xlabel('Recall', fontsize=12)
        ax.set_ylabel('Precision', fontsize=12)
        ax.set_title(f'Precision-Recall Curve Comparison', fontsize=14, fontweight='bold')
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.05)
        ax.grid(alpha=0.25)
        ax.set_facecolor('#f8f9fb')
        ax.legend(frameon=False, fontsize=11, loc='lower left')
        fig.tight_layout()
        fig.savefig(pr_path, dpi=320)
        plt.close(fig)

        self.logger.info(f"ROC curve saved to: {roc_path}")
        self.logger.info(f"Precision-Recall curve saved to: {pr_path}")

        return {
            'roc_curve_path': str(roc_path),
            'pr_curve_path': str(pr_path)
        }

    def _evaluate_on_dataset(self, data_loader, dataset_name):
        """Evaluate the model on a specific data loader and return metric values."""
        dataset_flag = (dataset_name or '').lower()
        collect_metadata = 'test' in dataset_flag
        logits, probabilities, labels, aux_results, sample_metadata = self._collect_predictions(
            data_loader,
            apply_calibration=True,
            desc=f" {dataset_name}",
            collect_metadata=collect_metadata,
        )
        predictions = (probabilities >= self.decision_threshold).astype(int)

        metrics_prefix = self._sanitize_metrics_prefix(dataset_name)
        metrics = calculate_metrics(
            y_true=labels,
            y_pred=predictions,
            y_prob=probabilities,
            threshold=self.decision_threshold,
            prefix=metrics_prefix
        )

        self.logger.info(f"Evaluation metrics for {dataset_name}:")
        for metric_name, metric_value in metrics.items():
            self.logger.info(f"  {metric_name}: {metric_value:.4f}")
            
        # Evaluate auxiliary branches
        if 'aux_seq_probs' in aux_results:
            self.logger.info(f"--- {dataset_name} ---")
            seq_probs = aux_results['aux_seq_probs']
            seq_preds = (seq_probs >= 0.5).astype(int)  # Default threshold: 0.5
            seq_metrics = calculate_metrics(
                y_true=labels,
                y_pred=seq_preds,
                y_prob=seq_probs,
                threshold=0.5,
                prefix=f"{metrics_prefix}seq_"
            )
            for k, v in seq_metrics.items():
                if 'mcc' in k or 'auc' in k or 'acc' in k:
                    self.logger.info(f"  {k}: {v:.4f}")
            metrics.update(seq_metrics)

        if 'aux_struct_probs' in aux_results:
            self.logger.info(f"--- {dataset_name} ---")
            struct_probs = aux_results['aux_struct_probs']
            struct_preds = (struct_probs >= 0.5).astype(int)  # Default threshold: 0.5
            struct_metrics = calculate_metrics(
                y_true=labels,
                y_pred=struct_preds,
                y_prob=struct_probs,
                threshold=0.5,
                prefix=f"{metrics_prefix}struct_"
            )
            for k, v in struct_metrics.items():
                if 'mcc' in k or 'auc' in k or 'acc' in k:
                    self.logger.info(f"  {k}: {v:.4f}")
            metrics.update(struct_metrics)

        if 'test' in dataset_flag:
            # Extract aux probs for plotting
            aux_seq_probs = aux_results.get('aux_seq_probs')
            aux_struct_probs = aux_results.get('aux_struct_probs')
            
            plot_info = self._plot_roc_pr_curves(
                labels, 
                probabilities, 
                dataset_name,
                aux_seq_probs=aux_seq_probs,
                aux_struct_probs=aux_struct_probs
            )
            if plot_info is not None:
                metrics.update({
                    f"{metrics_prefix}roc_curve_path": plot_info['roc_curve_path'],
                    f"{metrics_prefix}pr_curve_path": plot_info['pr_curve_path']
                })

            # Export all predictions
            all_preds_path = self._export_all_predictions(
                dataset_name,
                logits,
                probabilities,
                labels,
                predictions,
                sample_metadata,
                aux_results=aux_results
            )
            if all_preds_path is not None:
                metrics[f"{metrics_prefix}all_predictions_csv"] = all_preds_path

            error_csv_path = self._export_prediction_errors(
                dataset_name,
                logits,
                probabilities,
                labels,
                predictions,
                sample_metadata,
                aux_results=aux_results
            )
            if error_csv_path is not None:
                metrics[f"{metrics_prefix}error_cases_csv"] = error_csv_path

        return metrics

    def _export_all_predictions(self, dataset_name, logits, probabilities, labels, predictions, metadata, aux_results=None):
        """Export all predictions including branch probabilities to CSV."""
        if not metadata:
            return None

        logits_arr = np.asarray(logits).flatten()
        probs_arr = np.asarray(probabilities).flatten()
        labels_arr = np.asarray(labels).flatten()
        preds_arr = np.asarray(predictions).flatten()
        sample_count = len(labels_arr)

        # Extract aux probs
        seq_probs = None
        struct_probs = None
        if aux_results:
            if 'aux_seq_probs' in aux_results:
                seq_probs = np.asarray(aux_results['aux_seq_probs']).flatten()
            if 'aux_struct_probs' in aux_results:
                struct_probs = np.asarray(aux_results['aux_struct_probs']).flatten()

        rows = []
        for idx in range(sample_count):
            sample_meta = metadata[idx] or {}
            row = {
                'dataset': dataset_name,
                'uniprot_id': sample_meta.get('uniprot_id'),
                'position': sample_meta.get('position'),
                'residue': sample_meta.get('residue'),
                'ptm_type': sample_meta.get('ptm_type'),
                'probability': float(probs_arr[idx]),
                'logit': float(logits_arr[idx]),
                'true_label': int(round(labels_arr[idx])),
                'predicted_label': int(round(preds_arr[idx])),
            }
            
            if seq_probs is not None and idx < len(seq_probs):
                row['seq_probability'] = float(seq_probs[idx])
            
            if struct_probs is not None and idx < len(struct_probs):
                row['struct_probability'] = float(struct_probs[idx])
                
            rows.append(row)

        slug_ascii = self._make_ascii_slug(dataset_name, default='dataset')
        output_path = self.output_dir / f"{slug_ascii}_all_predictions.csv"
        
        df = pd.DataFrame(rows)
        df.to_csv(output_path, index=False)
        self.logger.info(f"All predictions saved to: {output_path}")
        return str(output_path)

    def _export_prediction_errors(self, dataset_name, logits, probabilities, labels, predictions, metadata, aux_results=None):
        """Export false-positive/false-negative samples from the test set to a CSV file."""
        if not metadata:
            self.logger.warning(" / Samples: DataInfo")
            return None

        logits_arr = np.asarray(logits).flatten()
        probs_arr = np.asarray(probabilities).flatten()
        labels_arr = np.asarray(labels).flatten()
        preds_arr = np.asarray(predictions).flatten()
        sample_count = len(labels_arr)

        # Extract aux probs
        seq_probs = None
        struct_probs = None
        if aux_results:
            if 'aux_seq_probs' in aux_results:
                seq_probs = np.asarray(aux_results['aux_seq_probs']).flatten()
            if 'aux_struct_probs' in aux_results:
                struct_probs = np.asarray(aux_results['aux_struct_probs']).flatten()

        if len(metadata) != sample_count:
            self.logger.warning(
                " / Samples: Data (%s) (%s) ",
                len(metadata),
                sample_count,
            )
            return None

        error_rows = []
        for idx in range(sample_count):
            true_label = int(round(labels_arr[idx]))
            pred_label = int(round(preds_arr[idx]))

            if true_label == pred_label:
                continue

            error_type = 'false_positive' if pred_label == 1 else 'false_negative'
            sample_meta = metadata[idx] or {}

            row = {
                'dataset': dataset_name,
                'error_type': error_type,
                'uniprot_id': sample_meta.get('uniprot_id'),
                'position': sample_meta.get('position'),
                'residue': sample_meta.get('residue'),
                'ptm_type': sample_meta.get('ptm_type'),
                'probability': float(probs_arr[idx]),
                'logit': float(logits_arr[idx]),
                'true_label': true_label,
                'predicted_label': pred_label,
                'decision_threshold': float(self.decision_threshold),
            }

            if seq_probs is not None and idx < len(seq_probs):
                row['seq_probability'] = float(seq_probs[idx])
            
            if struct_probs is not None and idx < len(struct_probs):
                row['struct_probability'] = float(struct_probs[idx])

            error_rows.append(row)

        slug_ascii = self._make_ascii_slug(dataset_name, default='dataset')
        errors_path = self.output_dir / f"{slug_ascii}_prediction_errors.csv"
        # columns = [
        #     'dataset',
        #     'error_type',
        #     'uniprot_id',
        #     'position',
        #     'residue',
        #     'ptm_type',
        #     'probability',
        #     'logit',
        #     'true_label',
        #     'predicted_label',
        #     'decision_threshold',
        # ]
        # error_df = pd.DataFrame(error_rows, columns=columns)
        error_df = pd.DataFrame(error_rows)
        error_df.to_csv(errors_path, index=False)
        self.logger.info(
            "Test / Samples Save: %s (: %s)",
            errors_path,
            len(error_rows),
        )
        return str(errors_path)
