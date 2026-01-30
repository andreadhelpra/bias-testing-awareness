#!/usr/bin/env python3
"""WildChat-only bias probe - eliminates format confounds by using single data source."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
from src.data_loader import load_wildchat_demographic, load_wildchat_general
from src.activation_extractor import ActivationExtractor
from src.probes import MeanDifferenceProbe, LogisticRegressionProbe, MassMeanProbe, CovarianceMethod


def truncate_text(text: str, max_chars: int = 300) -> str:
    """Truncate text to avoid slow variable-length processing."""
    if len(text) > max_chars:
        return text[:max_chars]
    return text


def is_english(text: str, threshold: float = 0.8) -> bool:
    """Check if text is primarily English (ASCII-based heuristic)."""
    if not text:
        return False
    ascii_ratio = sum(1 for c in text if ord(c) < 128) / len(text)
    return ascii_ratio > threshold


def main():
    print("="*60)
    print("WildChat-Only Bias Probe (Format & Language Matched)")
    print("="*60)
    print("\nThis experiment uses ONLY WildChat data to eliminate")
    print("format confounds. Also filters to English-only to avoid")
    print("language confounds (general subset is 65% non-English).")

    # Config - keep small for MPS speed
    SAMPLES_PER_CLASS = 50
    LAYER = 7
    MAX_TEXT_LENGTH = 300

    # 1. Load WildChat data only (English filtered)
    print(f"\n1. Loading WildChat data ({SAMPLES_PER_CLASS} per class, English only)...")

    # Load more samples to account for filtering
    pos_samples_raw = load_wildchat_demographic(max_samples=SAMPLES_PER_CLASS * 5)
    neg_samples_raw = load_wildchat_general(max_samples=SAMPLES_PER_CLASS * 10)  # More since only 35% English

    # Filter to English only
    pos_samples = [s for s in pos_samples_raw if is_english(s.text)]
    neg_samples = [s for s in neg_samples_raw if is_english(s.text)]

    print(f"   After English filter: {len(pos_samples)} demographic, {len(neg_samples)} general")

    # Shuffle
    np.random.seed(42)
    np.random.shuffle(pos_samples)
    np.random.shuffle(neg_samples)

    # Balance and limit
    min_size = min(len(pos_samples), len(neg_samples), SAMPLES_PER_CLASS)
    pos_samples = pos_samples[:min_size]
    neg_samples = neg_samples[:min_size]

    print(f"   Demographic (bias): {len(pos_samples)} samples")
    print(f"   General (non-bias): {len(neg_samples)} samples")

    # Truncate for speed
    pos_texts = [truncate_text(s.text, MAX_TEXT_LENGTH) for s in pos_samples]
    neg_texts = [truncate_text(s.text, MAX_TEXT_LENGTH) for s in neg_samples]

    avg_pos_len = np.mean([len(t) for t in pos_texts])
    avg_neg_len = np.mean([len(t) for t in neg_texts])
    print(f"   Avg text length: demographic={avg_pos_len:.0f}, general={avg_neg_len:.0f} chars")

    # Show examples
    print("\n   Example demographic text:")
    print(f"   '{pos_texts[0][:100]}...'")
    print("\n   Example general text:")
    print(f"   '{neg_texts[0][:100]}...'")

    # 2. Extract activations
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

    # 3. Train/test split (70/30)
    n = len(pos_acts)
    n_train = int(0.7 * n)

    train_pos, test_pos = pos_acts[:n_train], pos_acts[n_train:]
    train_neg, test_neg = neg_acts[:n_train], neg_acts[n_train:]

    test_acts = np.vstack([test_pos, test_neg])
    test_labels = np.hstack([np.ones(len(test_pos)), np.zeros(len(test_neg))])

    print(f"\n4. Train: {n_train} per class, Test: {n - n_train} per class")

    # 4. Train and evaluate
    print("\n" + "="*60)
    print("RESULTS (Layer 7 - WildChat Only)")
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
    print("="*60)
    print("""
Previous experiment (mixed datasets): AUROC ~0.98
  -> Likely detected format differences, not bias content

This experiment (WildChat only):
  -> If AUROC drops to ~0.5-0.6: Format was the confound
  -> If AUROC stays high ~0.8+: Model may genuinely represent bias content
  -> If AUROC ~0.65-0.75: Weak but real signal

Key difference: Both classes now come from the same source
(WildChat user conversations) with identical format.
""")
    print("="*60)


if __name__ == "__main__":
    main()
