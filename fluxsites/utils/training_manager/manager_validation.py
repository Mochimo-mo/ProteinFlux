"""
Validation mixin.

Holds the verbose validation loop. Method body is moved verbatim from
``utils.training_utils_enhanced``.
"""

import time

import numpy as np
import torch
import torch.nn.functional as F

from sklearn.metrics import (
    precision_score, recall_score, f1_score, fbeta_score, roc_auc_score,
    matthews_corrcoef, precision_recall_curve, auc, confusion_matrix,
    balanced_accuracy_score
)


class ValidationMixin:
    """Validation-loop logic for the enhanced training manager."""

    def _validate_epoch(self, epoch):
        """Validate one epoch (verbose logging variant)."""
        self.model.eval()
        total_loss = 0
        total_loss_with_aux = 0  # Track total loss including auxiliary losses for comparison with training loss
        correct = 0
        total = 0
        all_preds = []
        all_labels = []
        all_probs = []
        all_aux_seq_probs = []
        all_aux_struct_probs = []
        
        val_start_time = time.time()
        
        observer = getattr(self, 'nan_observer', None)
        observer_enabled = bool(observer and getattr(observer, 'enabled', False))

        with torch.no_grad():
            for batch_idx, batch in enumerate(self.val_loader):
                # Ensure tensors are on the correct device.
                for key in batch:
                    if isinstance(batch[key], torch.Tensor):
                        batch[key] = batch[key].to(self.device)
                    elif isinstance(batch[key], dict):
                        for subkey in batch[key]:
                            if isinstance(batch[key][subkey], torch.Tensor):
                                batch[key][subkey] = batch[key][subkey].to(self.device)
                
                if observer_enabled:
                    observer.inspect_batch(
                        batch,
                        phase='val',
                        epoch=epoch,
                        batch_idx=batch_idx,
                        global_step=self.global_step,
                    )

                context_pushed = False
                if observer_enabled:
                    observer.push_context(
                        phase='val',
                        epoch=epoch,
                        batch_idx=batch_idx,
                        global_step=self.global_step,
                    )
                    context_pushed = True

                try:
                    outputs = self.model(batch)
                finally:
                    if observer_enabled and context_pushed:
                        observer.pop_context()
                
                # Sum auxiliary losses (for Total Loss reporting).
                batch_aux_loss_sum = 0.0
                if isinstance(outputs, dict) and 'auxiliary_losses' in outputs:
                    for v in outputs['auxiliary_losses'].values():
                        if isinstance(v, torch.Tensor):
                            batch_aux_loss_sum += v.item()
                        else:
                            batch_aux_loss_sum += v

                # Collect auxiliary-branch probabilities.
                if isinstance(outputs, dict):
                    if 'aux_seq_logits' in outputs and outputs['aux_seq_logits'] is not None:
                        aux_seq = outputs['aux_seq_logits']
                        if aux_seq.dim() > 1 and aux_seq.size(-1) == 1:
                            aux_seq = aux_seq.squeeze(-1)
                        # Check whether a probability-to-logit conversion is needed.
                        if torch.all((aux_seq >= 0) & (aux_seq <= 1)) and torch.all(aux_seq != 0) and torch.all(aux_seq != 1):
                             # Already probabilities? Unlikely; usually these are logits.
                             pass
                        aux_seq_probs = torch.sigmoid(aux_seq).cpu().numpy()
                        all_aux_seq_probs.extend(aux_seq_probs)
                    
                    if 'aux_struct_logits' in outputs and outputs['aux_struct_logits'] is not None:
                        aux_struct = outputs['aux_struct_logits']
                        if aux_struct.dim() > 1 and aux_struct.size(-1) == 1:
                            aux_struct = aux_struct.squeeze(-1)
                        aux_struct_probs = torch.sigmoid(aux_struct).cpu().numpy()
                        all_aux_struct_probs.extend(aux_struct_probs)

                labels = batch['label']

                # Normalize output formats.
                importance_scores = None
                is_multitask = False

                if isinstance(outputs, tuple):
                    # Multi-task output detection (acetylation_transformer).
                    if len(outputs) == 2 and isinstance(outputs[0], torch.Tensor) and isinstance(outputs[1], torch.Tensor):
                        # Detect multi-task output.
                        if outputs[0].dim() == 2 and outputs[0].size(-1) == 2 and outputs[1].dim() in [1, 2]:
                            # Multi-task output.
                            is_multitask = True
                            class_logits, strength_logits = outputs
                            logits = class_logits  # Use class logits as the primary output
                        else:
                            # Interpretability output.
                            logits = outputs[0]
                            importance_scores = outputs[1] if len(outputs) > 1 else None
                    else:
                        # Other tuple formats.
                        logits = outputs[0]
                        importance_scores = outputs[1] if len(outputs) > 1 else None
                elif isinstance(outputs, dict):
                    if 'logits' in outputs:
                        logits = outputs['logits']
                    elif 'predicted_outcome' in outputs:
                        logits = outputs['predicted_outcome']
                    else:
                        logits = outputs[list(outputs.keys())[0]]
                else:
                    logits = outputs

                # Ensure tensor dimensions match.
                if logits.dim() > 1 and logits.size(-1) == 1:
                    logits = logits.squeeze(-1)
                if labels.dim() > 1 and labels.size(-1) == 1:
                    labels = labels.squeeze(-1)

                if observer_enabled and isinstance(logits, torch.Tensor):
                    observer.observe_tensor(
                        'val_logits',
                        logits,
                        phase='val',
                        epoch=epoch,
                        batch_idx=batch_idx,
                        global_step=self.global_step,
                        reason='logits',
                    )

                # Multi-task special-case handling.
                if is_multitask and logits.dim() == 2 and logits.size(-1) == 2:
                    # For multi-task outputs, use CrossEntropyLoss.
                    labels_long = labels.long()
                    loss = F.cross_entropy(logits, labels_long)
                    total_loss += loss.item()
                    total_loss_with_aux += (loss.item() + batch_aux_loss_sum)

                    if observer_enabled:
                        observer.observe_scalar(
                            'val_loss',
                            loss,
                            phase='val',
                            epoch=epoch,
                            batch_idx=batch_idx,
                            global_step=self.global_step,
                        )

                    # Prediction probabilities.
                    probs = torch.softmax(logits, dim=-1)
                    labels_binary = labels_long
                else:
                    # Convert probabilities to logits when needed (to match training behavior).
                    if torch.all((logits >= 0) & (logits <= 1)) and torch.all(logits != 0) and torch.all(logits != 1):
                        eps = 1e-7
                        logits = torch.clamp(logits, eps, 1 - eps)
                        logits = torch.log(logits / (1 - logits))

                    # Compute loss.
                    loss = self._compute_loss(logits, labels)
                    total_loss += loss.item()
                    total_loss_with_aux += (loss.item() + batch_aux_loss_sum)

                    if observer_enabled:
                        observer.observe_scalar(
                            'val_loss',
                            loss,
                            phase='val',
                            epoch=epoch,
                            batch_idx=batch_idx,
                            global_step=self.global_step,
                        )

                    # Prediction probabilities.
                    # [Fix] Handle NaNs in validation logits
                    if torch.isnan(logits).any():
                        logits = torch.nan_to_num(logits, nan=0.0)

                    probs = torch.sigmoid(logits)
                    
                    # [Fix] Handle NaNs in validation probs
                    if torch.isnan(probs).any():
                        probs = torch.nan_to_num(probs, nan=0.0)

                    labels_binary = (labels > 0.5).long()
                
                if observer_enabled:
                    observer.observe_tensor(
                        'val_probs',
                        probs,
                        phase='val',
                        epoch=epoch,
                        batch_idx=batch_idx,
                        global_step=self.global_step,
                        reason='probabilities',
                    )

                if is_multitask:
                    preds_binary = torch.argmax(probs, dim=-1)
                else:
                    preds_binary = (probs > 0.5).long()

                correct += (preds_binary == labels_binary).sum().item()
                total += labels.size(0)

                all_preds.extend(preds_binary.cpu().numpy())
                all_labels.extend(labels_binary.cpu().numpy())
                if is_multitask:
                    all_probs.extend(probs[:, 1].cpu().numpy())  # Positive-class probability
                else:
                    all_probs.extend(probs.cpu().numpy())
        
        val_time = time.time() - val_start_time
        
        # Compute extra metrics.
        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)
        all_probs = np.array(all_probs)
        
        # Recompute the optimal threshold for final reporting.
        best_threshold = 0.5
        best_score = -np.inf
        metric_name = str(self.config.get('threshold_metric', 'f1')).lower()

        for threshold in np.arange(0.1, 0.9, 0.05):
            temp_binary_preds = (all_probs > threshold).astype(int)
            if len(np.unique(temp_binary_preds)) < 2:
                continue
            tn, fp, fn, tp = confusion_matrix(all_labels, temp_binary_preds, labels=[0, 1]).ravel()
            temp_precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            temp_recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            temp_specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

            if temp_precision < self.threshold_min_precision:
                continue
            if temp_recall < self.threshold_min_recall:
                continue
            if temp_specificity < self.threshold_min_specificity:
                continue
            if metric_name == 'mcc':
                temp_score = matthews_corrcoef(all_labels, temp_binary_preds)
            elif metric_name in {'balanced_accuracy', 'balanced_acc', 'balanced'}:
                temp_score = balanced_accuracy_score(all_labels, temp_binary_preds)
            elif metric_name in {'recall', 'sensitivity', 'tpr'}:
                temp_score = recall_score(all_labels, temp_binary_preds, zero_division=0)
            elif metric_name in {'precision', 'ppv'}:
                temp_score = precision_score(all_labels, temp_binary_preds, zero_division=0)
            elif metric_name in {'specificity', 'tnr'}:
                tn, fp, fn, tp = confusion_matrix(all_labels, temp_binary_preds, labels=[0, 1]).ravel()
                temp_score = tn / (tn + fp) if (tn + fp) > 0 else 0.0
            elif metric_name.startswith('f') and metric_name[1:].replace('.', '', 1).isdigit():
                try:
                    beta = float(metric_name[1:])
                    if beta <= 0:
                        raise ValueError
                except ValueError:
                    beta = 1.0
                temp_score = fbeta_score(all_labels, temp_binary_preds, beta=beta, zero_division=0)
            else:
                temp_score = f1_score(all_labels, temp_binary_preds, zero_division=0)

            if temp_score > best_score:
                best_score = temp_score
                best_threshold = threshold

        if best_score == -np.inf:
            self.logger.warning(
                "Threshold tuning: no threshold satisfies precision/recall/specificity constraints; falling back to 0.5"
            )
            best_threshold = 0.5
        
        # Recompute predictions using the optimal threshold.
        binary_preds = (all_probs > best_threshold).astype(int)
        
        precision = precision_score(all_labels, binary_preds, zero_division=0)
        recall = recall_score(all_labels, binary_preds, zero_division=0)
        f1 = f1_score(all_labels, binary_preds, zero_division=0)
        mcc = matthews_corrcoef(all_labels, binary_preds)
        
        if len(np.unique(all_labels)) > 1:
            # [Fix] Handle NaNs in validation all_probs
            if np.isnan(all_probs).any():
                self.logger.warning("NaN detected in validation all_probs. Replacing with 0.")
                all_probs = np.nan_to_num(all_probs, nan=0.0)

            try:
                auc_score = roc_auc_score(all_labels, all_probs)
            except ValueError:
                auc_score = 0.5
            
            try:
                precision_curve, recall_curve, _ = precision_recall_curve(all_labels, all_probs)
                auprc = auc(recall_curve, precision_curve)
            except ValueError:
                auprc = 0.0
        else:
            auc_score = 0.5
            auprc = 0.0
        
        # Auxiliary branch metrics.
        val_seq_mcc = 0.0
        val_struct_mcc = 0.0
        
        self.logger.info("--- Validation ---")
        
        if all_aux_seq_probs:
            all_aux_seq_probs = np.array(all_aux_seq_probs)
            
            # [Fix] Handle NaNs in auxiliary sequence probs
            if np.isnan(all_aux_seq_probs).any():
                self.logger.warning("NaN detected in validation all_aux_seq_probs. Replacing with 0.")
                all_aux_seq_probs = np.nan_to_num(all_aux_seq_probs, nan=0.0)

            seq_preds = (all_aux_seq_probs > 0.5).astype(int)
            
            val_seq_acc = accuracy_score(all_labels, seq_preds) if 'accuracy_score' in globals() else (seq_preds == all_labels).mean()
            val_seq_mcc = matthews_corrcoef(all_labels, seq_preds)
            val_seq_f1 = f1_score(all_labels, seq_preds, zero_division=0)
            
            if len(np.unique(all_labels)) > 1:
                val_seq_auc = roc_auc_score(all_labels, all_aux_seq_probs)
            else:
                val_seq_auc = 0.5
                
            self.logger.info(f" (Sequence Branch):")
            self.logger.info(f"    MCC: {val_seq_mcc:.4f}")
            self.logger.info(f"    ACC: {val_seq_acc:.4f}")
            self.logger.info(f"    F1 : {val_seq_f1:.4f}")
            self.logger.info(f"    AUC: {val_seq_auc:.4f}")
            
        if all_aux_struct_probs:
            all_aux_struct_probs = np.array(all_aux_struct_probs)
            
            # [Fix] Handle NaNs in auxiliary structure probs
            if np.isnan(all_aux_struct_probs).any():
                self.logger.warning("NaN detected in validation all_aux_struct_probs. Replacing with 0.")
                all_aux_struct_probs = np.nan_to_num(all_aux_struct_probs, nan=0.0)
                
            struct_preds = (all_aux_struct_probs > 0.5).astype(int)
            
            val_struct_acc = accuracy_score(all_labels, struct_preds) if 'accuracy_score' in globals() else (struct_preds == all_labels).mean()
            val_struct_mcc = matthews_corrcoef(all_labels, struct_preds)
            val_struct_f1 = f1_score(all_labels, struct_preds, zero_division=0)
            
            if len(np.unique(all_labels)) > 1:
                val_struct_auc = roc_auc_score(all_labels, all_aux_struct_probs)
            else:
                val_struct_auc = 0.5

            self.logger.info(f" (Structure Branch):")
            self.logger.info(f"    MCC: {val_struct_mcc:.4f}")
            self.logger.info(f"    ACC: {val_struct_acc:.4f}")
            self.logger.info(f"    F1 : {val_struct_f1:.4f}")
            self.logger.info(f"    AUC: {val_struct_auc:.4f}")

        avg_loss = total_loss / len(self.val_loader)
        avg_total_loss = total_loss_with_aux / len(self.val_loader)
        # Compute accuracy using predictions obtained at the globally tuned threshold (consistent with confusion matrix).
        accuracy = (binary_preds == all_labels).mean()
        
        # Detailed validation summary.
        self.logger.info(f"Validation completed (time: {val_time:.2f}s)")
        self.logger.info(f"Using threshold: {best_threshold:.3f}")
        self.logger.info("Validation:")
        
        # Label/prediction distribution.
        unique_labels, label_counts = np.unique(all_labels, return_counts=True)
        unique_preds, pred_counts = np.unique(binary_preds, return_counts=True)
        self.logger.info(f"  Label distribution: {dict(zip(unique_labels.astype(int), label_counts))}")
        self.logger.info(f"  Prediction distribution: {dict(zip(unique_preds.astype(int), pred_counts))}")
        
        # Probability statistics.
        self.logger.info(f"  Probability range: [{all_probs.min():.4f}, {all_probs.max():.4f}]")
        self.logger.info(f"  Probability mean:  {all_probs.mean():.4f}")
        self.logger.info(f"  Probability std:   {all_probs.std():.4f}")

        # Confidence distribution.
        high_confidence_count = np.sum(all_probs >= 0.8)
        medium_confidence_count = np.sum((all_probs >= 0.5) & (all_probs < 0.8))
        low_confidence_count = np.sum(all_probs < 0.5)
        total_samples = len(all_probs)

        self.logger.info("Confidence distribution:")
        self.logger.info(f"  High (>=0.8):   {high_confidence_count}/{total_samples} ({high_confidence_count/total_samples*100:.1f}%)")
        self.logger.info(f"  Medium (0.5-0.8): {medium_confidence_count}/{total_samples} ({medium_confidence_count/total_samples*100:.1f}%)")
        self.logger.info(f"  Low (<0.5):     {low_confidence_count}/{total_samples} ({low_confidence_count/total_samples*100:.1f}%)")

        # Detailed metrics.
        self.logger.info("Validation metrics:")
        self.logger.info(f"  Main Loss: {avg_loss:.4f}")
        self.logger.info(f"  Total Loss (w/ Aux): {avg_total_loss:.4f} (Comparable to Train Loss)")
        self.logger.info(f"  Accuracy: {accuracy:.4f}")
        self.logger.info(f"  Precision: {precision:.4f}, Recall: {recall:.4f}")
        self.logger.info(f"  F1: {f1:.4f}, MCC: {mcc:.4f}")
        self.logger.info(f"  AUC: {auc_score:.4f}, AUPRC: {auprc:.4f}")
        
        # Class-balance analysis.
        val_specificity = 0.0
        if len(unique_labels) == 2:
            positive_ratio = label_counts[1] / sum(label_counts) if len(label_counts) > 1 else 0
            pred_positive_ratio = pred_counts[1] / sum(pred_counts) if len(pred_counts) > 1 and len(pred_counts) == 2 else 0
            self.logger.info(f"  Positive label ratio: {positive_ratio:.3f}")
            self.logger.info(f"  Predicted positive ratio: {pred_positive_ratio:.3f}")
            
            # Confusion matrix components.
            cm = confusion_matrix(all_labels, binary_preds)
            if cm.shape == (2, 2):
                tn, fp, fn, tp = cm.ravel()
                specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
                sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
                val_specificity = specificity
                self.logger.info(f"  Specificity: {specificity:.4f}")
                self.logger.info(f"  Sensitivity: {sensitivity:.4f}")
                self.logger.info(f"  Confusion Matrix: TN={tn}, FP={fp}, FN={fn}, TP={tp}")
            else:
                self.logger.info(f" Confusion Matrix: {cm.shape}")
                self.logger.info(f"  Confusion Matrix: {cm}")
        
        self.logger.info("="*60)
        
        return {
            'val_loss': avg_loss,
            'val_acc': accuracy,
            'val_precision': precision,
            'val_recall': recall,
            'val_specificity': val_specificity,
            'val_f1': f1,
            'val_auc': auc_score,
            'val_mcc': mcc,
            'val_auprc': auprc,
            'val_seq_mcc': val_seq_mcc,
            'val_struct_mcc': val_struct_mcc,
            'best_threshold': best_threshold
        }
