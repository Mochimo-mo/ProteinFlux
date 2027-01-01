import warnings
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, fbeta_score,
    roc_auc_score, average_precision_score, matthews_corrcoef,
    confusion_matrix, classification_report, log_loss, brier_score_loss
)


def calculate_metrics(y_true, y_pred, y_prob=None, threshold=0.5, prefix=""):
    """
    Calculate comprehensive classification metrics.
    
    Args:
        y_true: True binary labels
        y_pred: Predicted binary labels (if None, will be derived from y_prob)
        y_prob: Predicted probabilities (if None, metrics requiring probabilities will be skipped)
        threshold: Threshold for converting probabilities to binary predictions
        prefix: Prefix for metric names (e.g., 'train_', 'val_', 'test_')
        
    Returns:
        Dictionary of metrics
    """
    # If y_prob is provided but y_pred is not, derive y_pred from y_prob.
    # NOTE: the comparison operator must match ``calculate_optimal_threshold``
    # (>=) so that the threshold selected there is applied consistently here.
    if y_pred is None and y_prob is not None:
        y_pred = (y_prob >= threshold).astype(int)
    
    # Convert to numpy arrays if needed
    if isinstance(y_true, torch.Tensor):
        y_true = y_true.cpu().numpy()
    if isinstance(y_pred, torch.Tensor):
        y_pred = y_pred.cpu().numpy()
    if isinstance(y_prob, torch.Tensor) and y_prob is not None:
        y_prob = y_prob.cpu().numpy()
    
    # Ensure proper shape
    if len(y_true.shape) > 1 and y_true.shape[1] == 1:
        y_true = y_true.reshape(-1)
    if len(y_pred.shape) > 1 and y_pred.shape[1] == 1:
        y_pred = y_pred.reshape(-1)
    if y_prob is not None and len(y_prob.shape) > 1 and y_prob.shape[1] == 1:
        y_prob = y_prob.reshape(-1)
    
    # Initialize metrics dictionary
    metrics = {}
    
    # Basic metrics
    metrics[f"{prefix}accuracy"] = accuracy_score(y_true, y_pred)
    metrics[f"{prefix}precision"] = precision_score(y_true, y_pred, zero_division=0)
    metrics[f"{prefix}recall"] = recall_score(y_true, y_pred, zero_division=0)
    metrics[f"{prefix}f1"] = f1_score(y_true, y_pred, zero_division=0)
    metrics[f"{prefix}mcc"] = matthews_corrcoef(y_true, y_pred)
    
    # Calculate specificity (true negative rate)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    metrics[f"{prefix}specificity"] = tn / (tn + fp) if (tn + fp) > 0 else 0
    
    # Sensitivity (Recall) alias
    metrics[f"{prefix}sensitivity"] = metrics[f"{prefix}recall"]
    
    # Balanced accuracy (average of sensitivity and specificity)
    metrics[f"{prefix}balanced_accuracy"] = (metrics[f"{prefix}recall"] + metrics[f"{prefix}specificity"]) / 2
    
    # Probability-based metrics (if y_prob is provided)
    if y_prob is not None:
        # Do NOT silently swallow NaNs: a NaN in the probabilities makes every
        # probability-based metric meaningless. We surface it loudly, then
        # replace with 0.0 so downstream aggregation cannot crash on a metric
        # that has already been proven unreliable.
        n_nan = int(np.isnan(y_prob).sum())
        if n_nan > 0:
            warnings.warn(
                f"{prefix}metrics: y_prob contains {n_nan} NaN value(s); "
                "probability-based metrics are unreliable and NaNs were replaced with 0.0.",
                RuntimeWarning
            )
            y_prob = np.nan_to_num(y_prob, nan=0.0)

        # Check if both classes exist in the dataset
        n_classes = len(np.unique(y_true))
        if n_classes > 1:
            metrics[f"{prefix}roc_auc"] = roc_auc_score(y_true, y_prob)
            metrics[f"{prefix}pr_auc"] = average_precision_score(y_true, y_prob)
            metrics[f"{prefix}log_loss"] = log_loss(y_true, y_prob)
            metrics[f"{prefix}brier_score"] = brier_score_loss(y_true, y_prob)
        else:
            # Degenerate case: only one class present. ROC-AUC / PR-AUC are
            # undefined here. We emit a warning and report the null values so
            # the caller can see this is not a real measurement (rather than
            # silently treating 0.5 as a meaningful score).
            warnings.warn(
                f"{prefix}metrics: y_true contains a single class "
                f"({int(y_true[0])}); roc_auc/pr_auc are undefined and set to 0.5.",
                RuntimeWarning
            )
            metrics[f"{prefix}roc_auc"] = 0.5
            metrics[f"{prefix}pr_auc"] = float(y_true[0])  # 1.0 if all positive, 0.0 if all negative
            metrics[f"{prefix}log_loss"] = -np.log(0.5)
            metrics[f"{prefix}brier_score"] = 0.25

    return metrics


def calculate_optimal_threshold(
    y_true,
    y_prob,
    metric='f1',
    min_precision: float = 0.0,
    min_specificity: float = 0.0,
    min_recall: float = 0.0
):
    """
    Calculate the optimal threshold for converting probabilities to binary predictions.
    
    Args:
        y_true: True binary labels
        y_prob: Predicted probabilities
    metric: Metric to optimize ('f1', 'mcc', 'balanced_accuracy', 'precision', 'recall', 'specificity', 'f0.5', ...)
    min_precision: Minimum precision constraint a threshold must satisfy
    min_specificity: Minimum specificity (true negative rate) constraint
    min_recall: Minimum recall (sensitivity) constraint
        
    Returns:
        Optimal threshold, metric value at optimal threshold
    """
    # Convert to numpy arrays if needed
    if isinstance(y_true, torch.Tensor):
        y_true = y_true.cpu().numpy()
    if isinstance(y_prob, torch.Tensor):
        y_prob = y_prob.cpu().numpy()
    
    # Check for NaNs in y_prob
    if np.isnan(y_prob).any():
        warnings.warn(
            "calculate_optimal_threshold: y_prob contains NaN value(s); "
            "the selected threshold is unreliable (NaNs replaced with 0.0).",
            RuntimeWarning
        )
        y_prob = np.nan_to_num(y_prob, nan=0.0)

    # Ensure proper shape
    if len(y_true.shape) > 1 and y_true.shape[1] == 1:
        y_true = y_true.reshape(-1)
    if len(y_prob.shape) > 1 and y_prob.shape[1] == 1:
        y_prob = y_prob.reshape(-1)

    # Normalize metric name for comparison
    metric = (metric or 'f1').lower()

    n = int(y_true.size)
    if n == 0:
        warnings.warn(
            "calculate_optimal_threshold received empty arrays; falling back to 0.5",
            RuntimeWarning
        )
        return 0.5, -np.inf

    y_true = y_true.astype(np.float64)
    y_prob = y_prob.astype(np.float64)

    # Candidate thresholds are the distinct predicted probabilities (plus the
    # 0/1 boundaries), matching the historical behaviour. If there are too many
    # unique values we sub-sample to 1000 percentile points.
    thresholds = np.unique(y_prob)
    if len(thresholds) > 1000:
        percentiles = np.linspace(0, 100, 1000)
        thresholds = np.unique(np.percentile(y_prob, percentiles))
    if thresholds[0] > 0:
        thresholds = np.append([0.0], thresholds)
    if thresholds[-1] < 1:
        thresholds = np.append(thresholds, [1.0])

    # --- Vectorised confusion-matrix sweep ---------------------------------
    # The old implementation looped over every threshold and called sklearn
    # (confusion_matrix / f1_score / matthews_corrcoef) each iteration, i.e.
    # O(n_thresholds * n_samples). We instead sort once and read off the
    # cumulative confusion counts, giving O(n log n + n_thresholds).
    #
    # Sort probabilities descending: after the first k top-ranked samples are
    # predicted positive, ``cum_tp[k]`` positives have been captured. For a
    # threshold t the query set is exactly {p >= t}, whose size k is obtained
    # with a single binary search.
    order = np.argsort(-y_prob, kind="stable")
    cum_tp = np.concatenate(([0.0], np.cumsum(y_true[order])))  # length n + 1

    asc_prob = np.sort(y_prob)
    k = (n - np.searchsorted(asc_prob, thresholds, side="left")).astype(np.int64)

    total_pos = float(y_true.sum())
    total_neg = n - total_pos

    tp = cum_tp[k]
    fp = k - tp
    fn = total_pos - tp
    tn = total_neg - fp

    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.where((tp + fp) > 0, tp / (tp + fp), 0.0)
        recall = np.where((tp + fn) > 0, tp / (tp + fn), 0.0)
        specificity = np.where((tn + fp) > 0, tn / (tn + fp), 0.0)
        denom_f1 = 2 * tp + fp + fn
        f1 = np.where(denom_f1 > 0, 2 * tp / denom_f1, 0.0)
        mcc_denom = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        mcc = np.where(mcc_denom > 0, (tp * tn - fp * fn) / mcc_denom, 0.0)
        accuracy = (tp + tn) / n
        youden = recall + specificity - 1.0

    # Metric dispatch (constant across thresholds, so hoisted out of the loop).
    if metric == 'f1':
        scores = f1
    elif metric == 'mcc':
        scores = mcc
    elif metric in {'balanced_accuracy', 'balanced', 'balanced_acc'}:
        scores = (recall + specificity) / 2
    elif metric in {'recall', 'sensitivity', 'tpr'}:
        scores = recall
    elif metric in {'precision', 'ppv'}:
        scores = precision
    elif metric in {'specificity', 'tnr'}:
        scores = specificity
    elif metric in {'accuracy', 'acc'}:
        scores = accuracy
    elif metric in {'auroc', 'roc_auc'}:
        # Youden's J statistic (TPR - FPR) approximates the optimal ROC cutoff.
        scores = youden
    elif metric.startswith('f') and metric[1:].replace('.', '', 1).isdigit():
        try:
            beta = float(metric[1:])
            if beta <= 0:
                raise ValueError
        except ValueError:
            beta = 1.0
        b2 = beta * beta
        denom = (1 + b2) * tp + fp + b2 * fn
        scores = np.where(denom > 0, (1 + b2) * tp / denom, 0.0)
    else:
        raise ValueError(f"Unsupported metric: {metric}")

    # Apply the precision/recall/specificity constraints.
    feasible = (precision >= min_precision) & (recall >= min_recall) & (specificity >= min_specificity)
    scores = np.where(feasible, scores, -np.inf)

    best_idx = int(np.argmax(scores))
    best_threshold = float(thresholds[best_idx])
    best_metric = float(scores[best_idx])

    if best_metric == -np.inf:
        warnings.warn(
            "No threshold satisfied the provided precision/recall/specificity constraints; falling back to 0.5",
            RuntimeWarning
        )
        return 0.5, -np.inf

    return best_threshold, best_metric


def generate_threshold_curve(y_true, y_prob, metric='f1', num_thresholds=100):
    """
    Generate a curve of metric values for different thresholds.
    
    Args:
        y_true: True binary labels
        y_prob: Predicted probabilities
        metric: Metric to calculate ('f1', 'mcc', 'balanced_accuracy')
        num_thresholds: Number of thresholds to evaluate
        
    Returns:
        DataFrame with thresholds and corresponding metric values
    """
    # Convert to numpy arrays if needed
    if isinstance(y_true, torch.Tensor):
        y_true = y_true.cpu().numpy()
    if isinstance(y_prob, torch.Tensor):
        y_prob = y_prob.cpu().numpy()
    
    # Ensure proper shape
    if len(y_true.shape) > 1 and y_true.shape[1] == 1:
        y_true = y_true.reshape(-1)
    if len(y_prob.shape) > 1 and y_prob.shape[1] == 1:
        y_prob = y_prob.reshape(-1)
    
    # Generate thresholds
    thresholds = np.linspace(0, 1, num_thresholds)
    
    # Calculate metrics for each threshold
    results = []
    
    for threshold in thresholds:
        y_pred = (y_prob >= threshold).astype(int)
        
        # Calculate various metrics
        precision = precision_score(y_true, y_pred, zero_division=0)
        recall = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        mcc = matthews_corrcoef(y_true, y_pred)
        
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        balanced_acc = (recall + specificity) / 2
        
        results.append({
            'threshold': threshold,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'mcc': mcc,
            'specificity': specificity,
            'balanced_accuracy': balanced_acc
        })
    
    return pd.DataFrame(results)


def calculate_per_class_metrics(y_true, y_pred, labels=None, target_names=None):
    """
    Calculate per-class classification metrics.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        labels: List of labels to include in the report (default: None)
        target_names: List of target names (default: None)
        
    Returns:
        DataFrame with per-class metrics
    """
    # Get classification report as dictionary
    report = classification_report(y_true, y_pred, labels=labels, 
                                  target_names=target_names, output_dict=True)
    
    # Convert to DataFrame and return
    report_df = pd.DataFrame(report).transpose()
    
    return report_df


def calculate_expected_calibration_error(y_true, y_prob, n_bins=10):
    """
    Calculate Expected Calibration Error (ECE).
    
    Args:
        y_true: True binary labels
        y_prob: Predicted probabilities
        n_bins: Number of bins for calibration
        
    Returns:
        Expected calibration error (ECE)
    """
    # Convert to numpy arrays if needed
    if isinstance(y_true, torch.Tensor):
        y_true = y_true.cpu().numpy()
    if isinstance(y_prob, torch.Tensor):
        y_prob = y_prob.cpu().numpy()
    
    # Ensure proper shape
    if len(y_true.shape) > 1 and y_true.shape[1] == 1:
        y_true = y_true.reshape(-1)
    if len(y_prob.shape) > 1 and y_prob.shape[1] == 1:
        y_prob = y_prob.reshape(-1)
    
    # Define bins and bin the predicted probabilities
    bins = np.linspace(0., 1. + 1e-8, n_bins + 1)
    binids = np.digitize(y_prob, bins) - 1
    
    # Calculate average predicted probability in each bin
    bin_sums = np.bincount(binids, weights=y_prob, minlength=len(bins))
    bin_true = np.bincount(binids, weights=y_true, minlength=len(bins))
    bin_counts = np.bincount(binids, minlength=len(bins))
    
    # Avoid division by zero
    nonzero = bin_counts != 0
    bin_avgs = np.divide(bin_sums, bin_counts, out=np.zeros_like(bin_sums, dtype=float), where=nonzero)
    bin_true_avgs = np.divide(bin_true, bin_counts, out=np.zeros_like(bin_true, dtype=float), where=nonzero)
    
    # Calculate expected calibration error
    ece = np.sum(np.abs(bin_avgs - bin_true_avgs) * (bin_counts / len(y_true)))
    
    return ece


def calculate_metrics_over_time(y_true_list, y_prob_list, threshold=0.5):
    """
    Calculate metrics over time (e.g., over epochs).
    
    Args:
        y_true_list: List of true binary labels for each time point
        y_prob_list: List of predicted probabilities for each time point
        threshold: Threshold for converting probabilities to binary predictions
        
    Returns:
        DataFrame with metrics over time
    """
    metrics_list = []
    
    for i, (y_true, y_prob) in enumerate(zip(y_true_list, y_prob_list)):
        y_pred = (y_prob >= threshold).astype(int)
        metrics = calculate_metrics(y_true, y_pred, y_prob)
        metrics['time_point'] = i
        metrics_list.append(metrics)
    
    return pd.DataFrame(metrics_list) 