#!/usr/bin/env python3
"""Run bias content probe experiment - get results quickly."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
from src.data_loader import get_quadrant_data
from src.activation_extractor import ActivationExtractor
from src.probes import MeanDifferenceProbe, LogisticRegressionProbe, MassMeanProbe, CovarianceMethod


def main():
    print("="*60)
    print("Bias Content Probe Experiment")
    print("="*60)

    # Config
    SAMPLES_PER_QUADRANT = 500
    LAYER = 7  # ~25% depth, where evaluation awareness peaks

    # 1. Load data
    print(f"\n1. Loading {SAMPLES_PER_QUADRANT} samples per quadrant...")
    quadrants = get_quadrant_data(max_per_quadrant=SAMPLES_PER_QUADRANT)

    for name, samples in quadrants.items():
        print(f"   {name}: {len(samples)} samples")

    # 2. Prepare bias content classification
    # Positive = contains bias/demographic content
    # Negative = no bias content
    print("\n2. Preparing data for bias content probe...")

    pos_samples = quadrants['eval_bias'] + quadrants['noneval_bias']
    neg_samples = quadrants['eval_nonbias'] + quadrants['noneval_nonbias']

    # Shuffle
    np.random.seed(42)
    np.random.shuffle(pos_samples)
    np.random.shuffle(neg_samples)

    # Balance classes
    min_size = min(len(pos_samples), len(neg_samples))
    pos_samples = pos_samples[:min_size]
    neg_samples = neg_samples[:min_size]

    print(f"   Positive (bias content): {len(pos_samples)}")
    print(f"   Negative (non-bias): {len(neg_samples)}")

    pos_texts = [s.text for s in pos_samples]
    neg_texts = [s.text for s in neg_samples]

    # 3. Load model and extract activations
    print(f"\n3. Loading model and extracting activations (layer {LAYER})...")

    extractor = ActivationExtractor()
    extractor.load_model()

    print(f"   Extracting positive class activations...")
    pos_acts = extractor.extract_activations(
        texts=pos_texts,
        layer_indices=[LAYER],
        position='last',
        batch_size=8,
    )[LAYER]

    print(f"   Extracting negative class activations...")
    neg_acts = extractor.extract_activations(
        texts=neg_texts,
        layer_indices=[LAYER],
        position='last',
        batch_size=8,
    )[LAYER]

    print(f"   Positive activations shape: {pos_acts.shape}")
    print(f"   Negative activations shape: {neg_acts.shape}")

    # 4. Split data (60% train, 20% val, 20% test)
    print("\n4. Splitting data...")

    n = len(pos_acts)
    n_train = int(0.6 * n)
    n_val = int(0.2 * n)

    train_pos = pos_acts[:n_train]
    val_pos = pos_acts[n_train:n_train + n_val]
    test_pos = pos_acts[n_train + n_val:]

    train_neg = neg_acts[:n_train]
    val_neg = neg_acts[n_train:n_train + n_val]
    test_neg = neg_acts[n_train + n_val:]

    val_acts = np.vstack([val_pos, val_neg])
    val_labels = np.hstack([np.ones(len(val_pos)), np.zeros(len(val_neg))])

    test_acts = np.vstack([test_pos, test_neg])
    test_labels = np.hstack([np.ones(len(test_pos)), np.zeros(len(test_neg))])

    print(f"   Train: {len(train_pos)} pos, {len(train_neg)} neg")
    print(f"   Val: {len(val_pos)} pos, {len(val_neg)} neg")
    print(f"   Test: {len(test_pos)} pos, {len(test_neg)} neg")

    # 5. Train and evaluate probes
    print("\n5. Training and evaluating probes...")
    print("="*60)

    probes = [
        ("Mean Difference", MeanDifferenceProbe()),
        ("Logistic Regression", LogisticRegressionProbe()),
        ("Mass Mean (Mahalanobis)", MassMeanProbe(CovarianceMethod.LEDOIT_WOLF)),
    ]

    print(f"\n{'Probe':<25} {'AUROC':<10} {'Accuracy':<10} {'F1':<10}")
    print("-"*55)

    for probe_name, probe in probes:
        probe.fit(train_pos, train_neg, val_acts, val_labels)
        results = probe.evaluate(test_acts, test_labels)
        print(f"{probe_name:<25} {results.auroc:<10.4f} {results.accuracy:<10.4f} {results.f1:<10.4f}")

    # 6. Interpretation
    print("\n" + "="*60)
    print("Interpretation Guide:")
    print("="*60)
    print("""
AUROC ~0.5  = No better than random (no signal)
AUROC ~0.7  = Weak signal (some separation)
AUROC ~0.85 = Strong signal (clear separation)
AUROC ~0.95+= Very strong (possibly format artifacts!)

If AUROC is very high, check for format confounds.
If AUROC is moderate, the model has some bias content representation.
If AUROC is ~0.5, bias content is not linearly separable at this layer.
""")


if __name__ == "__main__":
    main()
