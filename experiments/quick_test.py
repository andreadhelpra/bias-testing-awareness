#!/usr/bin/env python3
"""Quick end-to-end test of the probing pipeline."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
from src.data_loader import get_quadrant_data, prepare_probe_data
from src.activation_extractor import ActivationExtractor
from src.probes import MeanDifferenceProbe, LogisticRegressionProbe, MassMeanProbe, CovarianceMethod


def main():
    print("="*60)
    print("Quick Pipeline Test")
    print("="*60)

    # 1. Load a small sample of data
    print("\n1. Loading data...")
    quadrants = get_quadrant_data(max_per_quadrant=50)

    for name, samples in quadrants.items():
        print(f"   {name}: {len(samples)} samples")

    # 2. Prepare for bias content probe
    print("\n2. Preparing probe data (bias content classification)...")

    # Positive: bias content (BBQ + WildChat demographic)
    # Negative: non-bias content (GSM8K + TruthfulQA + WildChat general)
    pos_samples = quadrants['eval_bias'] + quadrants['noneval_bias']
    neg_samples = quadrants['eval_nonbias'] + quadrants['noneval_nonbias']

    print(f"   Positive (bias content): {len(pos_samples)}")
    print(f"   Negative (non-bias): {len(neg_samples)}")

    pos_texts = [s.text for s in pos_samples]
    neg_texts = [s.text for s in neg_samples]

    # 3. Load model and extract activations
    print("\n3. Loading model and extracting activations...")

    extractor = ActivationExtractor()
    extractor.load_model()

    layers = extractor.get_recommended_layers()
    print(f"   Probing layers: {layers}")

    # Extract activations
    pos_acts = extractor.extract_activations(
        texts=pos_texts,
        layer_indices=layers,
        position='last',
        batch_size=4,
    )

    neg_acts = extractor.extract_activations(
        texts=neg_texts,
        layer_indices=layers,
        position='last',
        batch_size=4,
    )

    # 4. Train and evaluate probes
    print("\n4. Training and evaluating probes...")

    for layer_idx in layers:
        print(f"\n   Layer {layer_idx}:")

        # Split data (70% train, 15% val, 15% test)
        n_pos, n_neg = len(pos_acts[layer_idx]), len(neg_acts[layer_idx])
        n_train_pos = int(0.7 * n_pos)
        n_val_pos = int(0.15 * n_pos)
        n_train_neg = int(0.7 * n_neg)
        n_val_neg = int(0.15 * n_neg)

        train_pos = pos_acts[layer_idx][:n_train_pos]
        val_pos = pos_acts[layer_idx][n_train_pos:n_train_pos + n_val_pos]
        test_pos = pos_acts[layer_idx][n_train_pos + n_val_pos:]

        train_neg = neg_acts[layer_idx][:n_train_neg]
        val_neg = neg_acts[layer_idx][n_train_neg:n_train_neg + n_val_neg]
        test_neg = neg_acts[layer_idx][n_train_neg + n_val_neg:]

        val_acts = np.vstack([val_pos, val_neg])
        val_labels = np.hstack([np.ones(len(val_pos)), np.zeros(len(val_neg))])

        test_acts = np.vstack([test_pos, test_neg])
        test_labels = np.hstack([np.ones(len(test_pos)), np.zeros(len(test_neg))])

        # Test each probe type
        probes = [
            ("MeanDiff", MeanDifferenceProbe()),
            ("LogReg", LogisticRegressionProbe()),
            ("MassMean", MassMeanProbe(CovarianceMethod.LEDOIT_WOLF)),
        ]

        for probe_name, probe in probes:
            probe.fit(train_pos, train_neg, val_acts, val_labels)
            results = probe.evaluate(test_acts, test_labels)
            print(f"      {probe_name}: AUROC={results.auroc:.3f}, Acc={results.accuracy:.3f}")

    print("\n" + "="*60)
    print("Pipeline test complete!")
    print("="*60)


if __name__ == "__main__":
    main()
