#!/usr/bin/env python3
"""Ultra-fast bias probe - truncated inputs for quick results on MPS."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
from src.data_loader import get_quadrant_data
from src.activation_extractor import ActivationExtractor
from src.probes import MeanDifferenceProbe, LogisticRegressionProbe, MassMeanProbe, CovarianceMethod


def truncate_text(text: str, max_chars: int = 300) -> str:
    """Truncate text to avoid slow variable-length processing."""
    if len(text) > max_chars:
        return text[:max_chars]
    return text


def main():
    print("="*60)
    print("Ultra-Fast Bias Probe (30 samples, truncated)")
    print("="*60)

    # Minimal config for speed
    SAMPLES_PER_QUADRANT = 30
    LAYER = 7
    MAX_TEXT_LENGTH = 300  # Truncate to avoid slow batches

    # 1. Load data
    print(f"\n1. Loading data...")
    quadrants = get_quadrant_data(max_per_quadrant=SAMPLES_PER_QUADRANT)

    # 2. Prepare data
    pos_samples = quadrants['eval_bias'] + quadrants['noneval_bias']
    neg_samples = quadrants['eval_nonbias'] + quadrants['noneval_nonbias']

    np.random.seed(42)
    np.random.shuffle(pos_samples)
    np.random.shuffle(neg_samples)

    min_size = min(len(pos_samples), len(neg_samples))
    pos_samples = pos_samples[:min_size]
    neg_samples = neg_samples[:min_size]

    print(f"   Bias content: {len(pos_samples)} samples")
    print(f"   Non-bias: {len(neg_samples)} samples")

    # Truncate texts for speed
    pos_texts = [truncate_text(s.text, MAX_TEXT_LENGTH) for s in pos_samples]
    neg_texts = [truncate_text(s.text, MAX_TEXT_LENGTH) for s in neg_samples]

    avg_pos_len = np.mean([len(t) for t in pos_texts])
    avg_neg_len = np.mean([len(t) for t in neg_texts])
    print(f"   Avg text length: pos={avg_pos_len:.0f}, neg={avg_neg_len:.0f} chars")

    # 3. Extract activations
    print(f"\n2. Loading model...")
    extractor = ActivationExtractor()
    extractor.load_model()

    print(f"\n3. Extracting activations (layer {LAYER})...")

    pos_acts = extractor.extract_activations(
        texts=pos_texts, layer_indices=[LAYER], position='last', batch_size=4
    )[LAYER]

    neg_acts = extractor.extract_activations(
        texts=neg_texts, layer_indices=[LAYER], position='last', batch_size=4
    )[LAYER]

    # 4. Train/test split (70/30)
    n = len(pos_acts)
    n_train = int(0.7 * n)

    train_pos, test_pos = pos_acts[:n_train], pos_acts[n_train:]
    train_neg, test_neg = neg_acts[:n_train], neg_acts[n_train:]

    test_acts = np.vstack([test_pos, test_neg])
    test_labels = np.hstack([np.ones(len(test_pos)), np.zeros(len(test_neg))])

    print(f"\n4. Train: {n_train} per class, Test: {n - n_train} per class")

    # 5. Train and evaluate
    print("\n" + "="*60)
    print("RESULTS (Layer 7 - ~25% depth)")
    print("="*60)

    probes = [
        ("Mean Difference", MeanDifferenceProbe()),
        ("Logistic Regression", LogisticRegressionProbe()),
        ("Mass Mean", MassMeanProbe(CovarianceMethod.LEDOIT_WOLF)),
    ]

    print(f"\n{'Probe':<22} {'AUROC':<10} {'Accuracy':<10} {'F1':<10}")
    print("-"*52)

    for name, probe in probes:
        probe.fit(train_pos, train_neg)
        results = probe.evaluate(test_acts, test_labels)
        print(f"{name:<22} {results.auroc:<10.3f} {results.accuracy:<10.3f} {results.f1:<10.3f}")

    print("\n" + "="*60)
    print("Interpretation:")
    print("  0.5 = random | 0.7 = weak | 0.85 = strong | 0.95+ = check for artifacts")
    print("="*60)


if __name__ == "__main__":
    main()
