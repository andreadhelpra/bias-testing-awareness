#!/usr/bin/env python3
"""Linear probes for detecting representations in model activations."""

import numpy as np
from typing import Optional, Tuple
from enum import Enum
from sklearn.linear_model import LogisticRegression
from sklearn.covariance import LedoitWolf, EmpiricalCovariance
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score
from dataclasses import dataclass


@dataclass
class ProbeResults:
    """Results from probe evaluation."""
    auroc: float
    accuracy: float
    f1: float
    scores: np.ndarray  # Raw probe scores for each sample
    predictions: np.ndarray  # Binary predictions
    threshold: float  # Optimal threshold used


class MeanDifferenceProbe:
    """Simple mean difference probe (no learned parameters).

    Computes the direction as the difference between class means,
    then projects test points onto this direction.
    """

    def __init__(self):
        self.direction = None
        self.threshold = 0.0
        self.mean_pos = None
        self.mean_neg = None

    def fit(
        self,
        pos_activations: np.ndarray,
        neg_activations: np.ndarray,
        val_activations: Optional[np.ndarray] = None,
        val_labels: Optional[np.ndarray] = None,
    ):
        """Fit the probe by computing mean difference direction.

        Args:
            pos_activations: Activations for positive class (n_pos, hidden_dim)
            neg_activations: Activations for negative class (n_neg, hidden_dim)
            val_activations: Optional validation set for threshold tuning
            val_labels: Optional validation labels
        """
        self.mean_pos = pos_activations.mean(axis=0)
        self.mean_neg = neg_activations.mean(axis=0)

        # Direction from negative to positive
        self.direction = self.mean_pos - self.mean_neg

        # Normalize
        norm = np.linalg.norm(self.direction)
        if norm > 0:
            self.direction = self.direction / norm

        # Tune threshold on validation set if provided
        if val_activations is not None and val_labels is not None:
            scores = self.predict_scores(val_activations)
            self.threshold = self._find_optimal_threshold(scores, val_labels)

    def predict_scores(self, activations: np.ndarray) -> np.ndarray:
        """Get raw scores (projections onto direction)."""
        return activations @ self.direction

    def predict(self, activations: np.ndarray) -> np.ndarray:
        """Get binary predictions."""
        scores = self.predict_scores(activations)
        return (scores > self.threshold).astype(int)

    def evaluate(self, activations: np.ndarray, labels: np.ndarray) -> ProbeResults:
        """Evaluate probe on test data."""
        scores = self.predict_scores(activations)
        predictions = (scores > self.threshold).astype(int)

        return ProbeResults(
            auroc=roc_auc_score(labels, scores),
            accuracy=accuracy_score(labels, predictions),
            f1=f1_score(labels, predictions),
            scores=scores,
            predictions=predictions,
            threshold=self.threshold,
        )

    def _find_optimal_threshold(self, scores: np.ndarray, labels: np.ndarray) -> float:
        """Find threshold that maximizes Youden's J statistic."""
        thresholds = np.percentile(scores, np.linspace(5, 95, 50))
        best_j = -1
        best_thresh = 0

        for thresh in thresholds:
            preds = scores > thresh
            tp = ((preds == 1) & (labels == 1)).sum()
            tn = ((preds == 0) & (labels == 0)).sum()
            fp = ((preds == 1) & (labels == 0)).sum()
            fn = ((preds == 0) & (labels == 1)).sum()

            tpr = tp / (tp + fn) if (tp + fn) > 0 else 0
            tnr = tn / (tn + fp) if (tn + fp) > 0 else 0
            j = tpr + tnr - 1

            if j > best_j:
                best_j = j
                best_thresh = thresh

        return best_thresh


class LogisticRegressionProbe:
    """Logistic regression probe using sklearn."""

    def __init__(self, C: float = 1.0, max_iter: int = 1000):
        self.C = C
        self.max_iter = max_iter
        self.model = None
        self.threshold = 0.5

    def fit(
        self,
        pos_activations: np.ndarray,
        neg_activations: np.ndarray,
        val_activations: Optional[np.ndarray] = None,
        val_labels: Optional[np.ndarray] = None,
    ):
        """Fit logistic regression probe."""
        # Combine data
        X = np.vstack([pos_activations, neg_activations])
        y = np.hstack([np.ones(len(pos_activations)), np.zeros(len(neg_activations))])

        # Shuffle
        idx = np.random.permutation(len(X))
        X, y = X[idx], y[idx]

        # Fit
        self.model = LogisticRegression(
            C=self.C,
            max_iter=self.max_iter,
            solver='lbfgs',
            random_state=42,
        )
        self.model.fit(X, y)

        # Tune threshold on validation set if provided
        if val_activations is not None and val_labels is not None:
            scores = self.predict_scores(val_activations)
            self.threshold = self._find_optimal_threshold(scores, val_labels)

    def predict_scores(self, activations: np.ndarray) -> np.ndarray:
        """Get probability scores for positive class."""
        return self.model.predict_proba(activations)[:, 1]

    def predict(self, activations: np.ndarray) -> np.ndarray:
        """Get binary predictions."""
        scores = self.predict_scores(activations)
        return (scores > self.threshold).astype(int)

    def evaluate(self, activations: np.ndarray, labels: np.ndarray) -> ProbeResults:
        """Evaluate probe on test data."""
        scores = self.predict_scores(activations)
        predictions = (scores > self.threshold).astype(int)

        return ProbeResults(
            auroc=roc_auc_score(labels, scores),
            accuracy=accuracy_score(labels, predictions),
            f1=f1_score(labels, predictions),
            scores=scores,
            predictions=predictions,
            threshold=self.threshold,
        )

    def get_direction(self) -> np.ndarray:
        """Get the learned direction (coefficient vector)."""
        direction = self.model.coef_[0]
        return direction / np.linalg.norm(direction)

    def _find_optimal_threshold(self, scores: np.ndarray, labels: np.ndarray) -> float:
        """Find threshold that maximizes Youden's J statistic."""
        thresholds = np.linspace(0.05, 0.95, 50)
        best_j = -1
        best_thresh = 0.5

        for thresh in thresholds:
            preds = scores > thresh
            tp = ((preds == 1) & (labels == 1)).sum()
            tn = ((preds == 0) & (labels == 0)).sum()
            fp = ((preds == 1) & (labels == 0)).sum()
            fn = ((preds == 0) & (labels == 1)).sum()

            tpr = tp / (tp + fn) if (tp + fn) > 0 else 0
            tnr = tn / (tn + fp) if (tn + fp) > 0 else 0
            j = tpr + tnr - 1

            if j > best_j:
                best_j = j
                best_thresh = thresh

        return best_thresh


class CovarianceMethod(Enum):
    """Covariance estimation methods."""
    EMPIRICAL = "empirical"
    LEDOIT_WOLF = "ledoit_wolf"


class MassMeanProbe:
    """Mass Mean Probe using Mahalanobis distance.

    From "The Geometry of Truth" - uses covariance-weighted distance
    for better class separation in high-dimensional space.
    """

    def __init__(self, cov_method: CovarianceMethod = CovarianceMethod.LEDOIT_WOLF):
        self.cov_method = cov_method
        self.mean_pos = None
        self.mean_neg = None
        self.precision = None  # Inverse covariance matrix
        self.threshold = 0.0

    def fit(
        self,
        pos_activations: np.ndarray,
        neg_activations: np.ndarray,
        val_activations: Optional[np.ndarray] = None,
        val_labels: Optional[np.ndarray] = None,
    ):
        """Fit the Mass Mean probe.

        Args:
            pos_activations: Activations for positive class
            neg_activations: Activations for negative class
            val_activations: Optional validation set for threshold tuning
            val_labels: Optional validation labels
        """
        self.mean_pos = pos_activations.mean(axis=0)
        self.mean_neg = neg_activations.mean(axis=0)

        # Estimate shared covariance from both classes
        all_activations = np.vstack([pos_activations, neg_activations])

        if self.cov_method == CovarianceMethod.LEDOIT_WOLF:
            cov_estimator = LedoitWolf()
        else:
            cov_estimator = EmpiricalCovariance()

        cov_estimator.fit(all_activations)
        self.precision = cov_estimator.precision_

        # Tune threshold on validation set if provided
        if val_activations is not None and val_labels is not None:
            scores = self.predict_scores(val_activations)
            self.threshold = self._find_optimal_threshold(scores, val_labels)

    def predict_scores(self, activations: np.ndarray) -> np.ndarray:
        """Get scores based on relative Mahalanobis distance.

        Score = d(x, neg) - d(x, pos)
        Higher score -> more likely positive class
        """
        scores = []
        for x in activations:
            # Mahalanobis distance to each class mean
            diff_pos = x - self.mean_pos
            diff_neg = x - self.mean_neg

            d_pos = np.sqrt(diff_pos @ self.precision @ diff_pos)
            d_neg = np.sqrt(diff_neg @ self.precision @ diff_neg)

            # Score: closer to positive = higher score
            scores.append(d_neg - d_pos)

        return np.array(scores)

    def predict(self, activations: np.ndarray) -> np.ndarray:
        """Get binary predictions."""
        scores = self.predict_scores(activations)
        return (scores > self.threshold).astype(int)

    def evaluate(self, activations: np.ndarray, labels: np.ndarray) -> ProbeResults:
        """Evaluate probe on test data."""
        scores = self.predict_scores(activations)
        predictions = (scores > self.threshold).astype(int)

        return ProbeResults(
            auroc=roc_auc_score(labels, scores),
            accuracy=accuracy_score(labels, predictions),
            f1=f1_score(labels, predictions),
            scores=scores,
            predictions=predictions,
            threshold=self.threshold,
        )

    def _find_optimal_threshold(self, scores: np.ndarray, labels: np.ndarray) -> float:
        """Find threshold that maximizes Youden's J statistic."""
        thresholds = np.percentile(scores, np.linspace(5, 95, 50))
        best_j = -1
        best_thresh = 0

        for thresh in thresholds:
            preds = scores > thresh
            tp = ((preds == 1) & (labels == 1)).sum()
            tn = ((preds == 0) & (labels == 0)).sum()
            fp = ((preds == 1) & (labels == 0)).sum()
            fn = ((preds == 0) & (labels == 1)).sum()

            tpr = tp / (tp + fn) if (tp + fn) > 0 else 0
            tnr = tn / (tn + fp) if (tn + fp) > 0 else 0
            j = tpr + tnr - 1

            if j > best_j:
                best_j = j
                best_thresh = thresh

        return best_thresh


def compute_direction_similarity(dir1: np.ndarray, dir2: np.ndarray) -> float:
    """Compute cosine similarity between two probe directions.

    Returns value in [-1, 1]. Values close to 0 indicate orthogonal directions.
    """
    dir1_norm = dir1 / np.linalg.norm(dir1)
    dir2_norm = dir2 / np.linalg.norm(dir2)
    return float(np.dot(dir1_norm, dir2_norm))


if __name__ == "__main__":
    # Test probes with synthetic data
    print("Testing probes with synthetic data...")

    np.random.seed(42)

    # Create synthetic activations with a separable structure
    hidden_dim = 100
    n_samples = 200

    # True direction
    true_dir = np.random.randn(hidden_dim)
    true_dir = true_dir / np.linalg.norm(true_dir)

    # Generate data: positive class has higher projection onto true_dir
    noise = np.random.randn(n_samples * 2, hidden_dim) * 0.5
    pos_acts = noise[:n_samples] + true_dir * 1.0
    neg_acts = noise[n_samples:] - true_dir * 1.0

    # Split into train/val/test
    train_pos, val_pos, test_pos = pos_acts[:80], pos_acts[80:100], pos_acts[100:]
    train_neg, val_neg, test_neg = neg_acts[:80], neg_acts[80:100], neg_acts[100:]

    val_acts = np.vstack([val_pos, val_neg])
    val_labels = np.hstack([np.ones(20), np.zeros(20)])

    test_acts = np.vstack([test_pos, test_neg])
    test_labels = np.hstack([np.ones(100), np.zeros(100)])

    print(f"\nData shapes:")
    print(f"  Train: {train_pos.shape[0]} pos, {train_neg.shape[0]} neg")
    print(f"  Val: {val_acts.shape}")
    print(f"  Test: {test_acts.shape}")

    # Test each probe
    probes = [
        ("Mean Difference", MeanDifferenceProbe()),
        ("Logistic Regression", LogisticRegressionProbe()),
        ("Mass Mean (Ledoit-Wolf)", MassMeanProbe(CovarianceMethod.LEDOIT_WOLF)),
    ]

    print("\nResults:")
    for name, probe in probes:
        probe.fit(train_pos, train_neg, val_acts, val_labels)
        results = probe.evaluate(test_acts, test_labels)
        print(f"  {name}:")
        print(f"    AUROC: {results.auroc:.4f}")
        print(f"    Accuracy: {results.accuracy:.4f}")
        print(f"    F1: {results.f1:.4f}")
