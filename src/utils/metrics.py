"""
Evaluation Metrics Utilities for Text Classification and Generation.
"""
from typing import Dict, Any, List, Union
import numpy as np


def compute_classification_metrics(y_true: Union[List[int], np.ndarray],
                                    y_pred: Union[List[int], np.ndarray]) -> Dict[str, float]:
    """
    Computes Standard Classification Metrics: Accuracy, Precision, Recall, F1-Score.
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    accuracy = float(np.mean(y_true == y_pred))
    
    # Macro averages for multi-class/binary
    classes = np.unique(np.concatenate([y_true, y_pred]))
    precisions, recalls, f1s = [], [], []
    
    for c in classes:
        tp = np.sum((y_true == c) & (y_pred == c))
        fp = np.sum((y_true != c) & (y_pred == c))
        fn = np.sum((y_true == c) & (y_pred != c))
        
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
        
        precisions.append(prec)
        recalls.append(rec)
        f1s.append(f1)
        
    return {
        "accuracy": accuracy,
        "precision": float(np.mean(precisions)),
        "recall": float(np.mean(recalls)),
        "f1_score": float(np.mean(f1s))
    }


def compute_perplexity(loss: float) -> float:
    """
    Calculates Perplexity (PPL) from cross entropy loss: PPL = exp(loss).
    """
    return float(np.exp(loss))


def compute_top_k_accuracy(logits: np.ndarray, targets: np.ndarray, ks: List[int] = [1, 5, 10]) -> Dict[str, float]:
    """
    Computes Top-K accuracy for language modeling token prediction.
    """
    results = {}
    total_tokens = targets.shape[0]
    
    for k in ks:
        if k > logits.shape[-1]:
            k_eff = logits.shape[-1]
        else:
            k_eff = k
        # Get top-k indices along last dimension
        top_k_indices = np.argsort(logits, axis=-1)[:, -k_eff:]
        correct = np.any(top_k_indices == targets[:, None], axis=-1)
        acc = float(np.sum(correct) / total_tokens)
        results[f"top_{k}_accuracy"] = acc
        
    return results
