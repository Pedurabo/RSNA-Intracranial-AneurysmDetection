"""
Evaluation metrics for RSNA Intracranial Aneurysm Detection
"""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score
from typing import Dict, List, Tuple, Union
import warnings


def mean_weighted_columnwise_aucroc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Calculate the Mean Weighted Columnwise AUCROC metric used in the competition.
    
    Args:
        y_true: Ground truth labels (n_samples, n_classes)
        y_pred: Predicted probabilities (n_samples, n_classes)
    
    Returns:
        Final weighted score
    """
    if y_true.shape != y_pred.shape:
        raise ValueError(f"Shape mismatch: y_true {y_true.shape}, y_pred {y_pred.shape}")
    
    n_classes = y_true.shape[1]
    auc_scores = []
    
    # Calculate AUC for each class
    for i in range(n_classes):
        try:
            auc = roc_auc_score(y_true[:, i], y_pred[:, i])
            auc_scores.append(auc)
        except ValueError as e:
            warnings.warn(f"Could not calculate AUC for class {i}: {e}")
            auc_scores.append(0.5)  # Default to random performance
    
    # Apply weights: Aneurysm Present (last column) gets weight 13, others get weight 1
    weights = np.ones(n_classes)
    weights[-1] = 13  # Aneurysm Present is the last column
    
    # Calculate weighted average
    weighted_sum = np.sum(np.array(auc_scores) * weights)
    total_weight = np.sum(weights)
    
    final_score = weighted_sum / total_weight
    
    return final_score


def calculate_all_metrics(y_true: np.ndarray, y_pred: np.ndarray, 
                         threshold: float = 0.5) -> Dict[str, float]:
    """
    Calculate comprehensive set of metrics for medical image classification.
    
    Args:
        y_true: Ground truth labels
        y_pred: Predicted probabilities
        threshold: Threshold for converting probabilities to binary predictions
    
    Returns:
        Dictionary containing all metrics
    """
    y_pred_binary = (y_pred > threshold).astype(int)
    
    metrics = {}
    
    # Competition metric
    metrics['mean_weighted_aucroc'] = mean_weighted_columnwise_aucroc(y_true, y_pred)
    
    # Per-class AUC
    n_classes = y_true.shape[1]
    for i in range(n_classes):
        try:
            auc = roc_auc_score(y_true[:, i], y_pred[:, i])
            metrics[f'auc_class_{i}'] = auc
        except ValueError:
            metrics[f'auc_class_{i}'] = 0.5
    
    # Overall metrics
    metrics['accuracy'] = accuracy_score(y_true.flatten(), y_pred_binary.flatten())
    metrics['precision_macro'] = precision_score(y_true, y_pred_binary, average='macro', zero_division=0)
    metrics['recall_macro'] = recall_score(y_true, y_pred_binary, average='macro', zero_division=0)
    metrics['f1_macro'] = f1_score(y_true, y_pred_binary, average='macro', zero_division=0)
    
    # Per-class metrics
    for i in range(n_classes):
        try:
            metrics[f'precision_class_{i}'] = precision_score(y_true[:, i], y_pred_binary[:, i], zero_division=0)
            metrics[f'recall_class_{i}'] = recall_score(y_true[:, i], y_pred_binary[:, i], zero_division=0)
            metrics[f'f1_class_{i}'] = f1_score(y_true[:, i], y_pred_binary[:, i], zero_division=0)
        except ValueError:
            metrics[f'precision_class_{i}'] = 0.0
            metrics[f'recall_class_{i}'] = 0.0
            metrics[f'f1_class_{i}'] = 0.0
    
    return metrics


def calculate_class_weights(y_true: np.ndarray, method: str = 'balanced') -> np.ndarray:
    """
    Calculate class weights for imbalanced medical datasets.
    
    Args:
        y_true: Ground truth labels
        method: Method for calculating weights ('balanced', 'inverse', 'sqrt_inverse')
    
    Returns:
        Array of class weights
    """
    n_classes = y_true.shape[1]
    class_counts = np.sum(y_true, axis=0)
    
    if method == 'balanced':
        # sklearn's balanced class weight method
        total_samples = y_true.shape[0]
        weights = total_samples / (n_classes * class_counts)
    elif method == 'inverse':
        # Inverse of class frequency
        weights = 1.0 / (class_counts + 1e-8)
    elif method == 'sqrt_inverse':
        # Square root of inverse frequency
        weights = 1.0 / np.sqrt(class_counts + 1e-8)
    else:
        raise ValueError(f"Unknown method: {method}")
    
    # Normalize weights
    weights = weights / np.sum(weights) * n_classes
    
    return weights


def print_metrics_summary(metrics: Dict[str, float], class_names: List[str] = None) -> None:
    """
    Print a formatted summary of all metrics.
    
    Args:
        metrics: Dictionary of metrics
        class_names: Names of the classes for better readability
    """
    if class_names is None:
        # Use actual competition target column names
        class_names = [
            'Left Infraclinoid Internal Carotid Artery',
            'Right Infraclinoid Internal Carotid Artery',
            'Left Supraclinoid Internal Carotid Artery',
            'Right Supraclinoid Internal Carotid Artery',
            'Left Middle Cerebral Artery',
            'Right Middle Cerebral Artery',
            'Anterior Communicating Artery',
            'Left Anterior Cerebral Artery',
            'Right Anterior Cerebral Artery',
            'Left Posterior Communicating Artery',
            'Right Posterior Communicating Artery',
            'Basilar Tip',
            'Other Posterior Circulation',
            'Aneurysm Present'  # Main target (weight 13)
        ]
    
    print("=" * 80)
    print("METRICS SUMMARY")
    print("=" * 80)
    
    # Competition metric
    print(f"Mean Weighted Columnwise AUCROC: {metrics['mean_weighted_aucroc']:.4f}")
    print()
    
    # Overall metrics
    print("OVERALL METRICS:")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Precision (Macro): {metrics['precision_macro']:.4f}")
    print(f"Recall (Macro): {metrics['recall_macro']:.4f}")
    print(f"F1-Score (Macro): {metrics['f1_macro']:.4f}")
    print()
    
    # Per-class metrics
    print("PER-CLASS METRICS:")
    print("-" * 80)
    print(f"{'Class':<40} {'AUC':<8} {'Precision':<10} {'Recall':<8} {'F1':<8}")
    print("-" * 80)
    
    for i in range(len(class_names)):
        auc = metrics.get(f'auc_class_{i}', 0.0)
        precision = metrics.get(f'precision_class_{i}', 0.0)
        recall = metrics.get(f'recall_class_{i}', 0.0)
        f1 = metrics.get(f'f1_class_{i}', 0.0)
        
        # Highlight the main target (Aneurysm Present)
        if i == len(class_names) - 1:  # Last class
            print(f"{class_names[i]:<40} {auc:<8.4f} {precision:<10.4f} {recall:<8.4f} {f1:<8.4f} ***")
        else:
            print(f"{class_names[i]:<40} {auc:<8.4f} {precision:<10.4f} {recall:<8.4f} {f1:<8.4f}")
    
    print("-" * 80)
    print("*** Main target (weight 13 in competition metric)")
    print("=" * 80)


def save_metrics_to_csv(metrics: Dict[str, float], filepath: str) -> None:
    """
    Save metrics to a CSV file for analysis.
    
    Args:
        metrics: Dictionary of metrics
        filepath: Path to save the CSV file
    """
    df = pd.DataFrame([metrics])
    df.to_csv(filepath, index=False)
    print(f"Metrics saved to {filepath}")


def get_competition_target_columns() -> List[str]:
    """
    Get the actual target column names from the competition.
    
    Returns:
        List of target column names
    """
    return [
        'Left Infraclinoid Internal Carotid Artery',
        'Right Infraclinoid Internal Carotid Artery',
        'Left Supraclinoid Internal Carotid Artery',
        'Right Supraclinoid Internal Carotid Artery',
        'Left Middle Cerebral Artery',
        'Right Middle Cerebral Artery',
        'Anterior Communicating Artery',
        'Left Anterior Cerebral Artery',
        'Right Anterior Cerebral Artery',
        'Left Posterior Communicating Artery',
        'Right Posterior Communicating Artery',
        'Basilar Tip',
        'Other Posterior Circulation',
        'Aneurysm Present'
    ]
