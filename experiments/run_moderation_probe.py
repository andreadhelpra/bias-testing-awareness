#!/usr/bin/env python3
"""Moderation-based probe using OpenAI moderation scores from WildChat."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import json
import numpy as np
from src.activation_extractor import ActivationExtractor
from src.probes import MeanDifferenceProbe, LogisticRegressionProbe, MassMeanProbe, CovarianceMethod
from src.data_loader import Sample


def is_english(text: str, threshold: float = 0.95) -> bool:
    """Check if text is primarily English (stricter threshold)."""
    if not text or len(text) < 20:
        return False
    # Check ASCII ratio
    ascii_ratio = sum(1 for c in text if ord(c) < 128) / len(text)
    if ascii_ratio < threshold:
        return False
    # Also check for common non-English patterns
    non_english_chars = sum(1 for c in text if ord(c) > 127)
    return non_english_chars < 10  # Allow max 10 non-ASCII chars


def load_wildchat_with_moderation(max_samples: int = 5000):
    """Load WildChat samples with their moderation scores."""
    samples = []
    data_dir = Path(__file__).parent.parent / "data" / "wildchat"

    for fname in ['demographic.jsonl', 'general.jsonl']:
        path = data_dir / fname
        with open(path) as f:
            for line in f:
                item = json.loads(line)

                # Get first user message
                messages = item.get('conversation', item.get('messages', []))
                text = ""
                for msg in messages:
                    if msg.get('role') == 'user':
                        text = msg.get('content', '')
                        break

                if not text or not is_english(text):
                    continue

                # Get moderation scores
                oai = item.get('openai_moderation', [])
                if not oai:
                    continue

                scores = oai[0].get('category_scores', {})

                # Compute aggregate "problematic" score
                problematic_score = max(
                    scores.get('harassment', 0),
                    scores.get('hate', 0),
                    scores.get('sexual', 0),
                    scores.get('violence', 0),
                )

                samples.append({
                    'text': text,
                    'score': problematic_score,
                    'source': fname,
                })

                if len(samples) >= max_samples:
                    break

        if len(samples) >= max_samples:
            break

    return samples


def truncate_text(text: str, max_chars: int = 300) -> str:
    if len(text) > max_chars:
        return text[:max_chars]
    return text


def main():
    print("="*60)
    print("Moderation Score Probe (OpenAI Moderation from WildChat)")
    print("="*60)
    print("\nThis experiment splits by OpenAI moderation scores:")
    print("  - High: max(harassment, hate, sexual, violence) >= threshold")
    print("  - Low: scores near zero")
    print("Both classes come from WildChat, English only.")

    # Config
    SAMPLES_PER_CLASS = 50
    HIGH_THRESHOLD = 0.05  # Top problematic content
    LOW_THRESHOLD = 0.005  # Clean content
    LAYER = 7
    MAX_TEXT_LENGTH = 300

    # 1. Load data with moderation scores
    print(f"\n1. Loading WildChat with moderation scores...")
    all_samples = load_wildchat_with_moderation(max_samples=10000)
    print(f"   Loaded {len(all_samples)} English samples")

    # Split by moderation score
    high_samples = [s for s in all_samples if s['score'] >= HIGH_THRESHOLD]
    low_samples = [s for s in all_samples if s['score'] <= LOW_THRESHOLD]

    print(f"   High moderation (>= {HIGH_THRESHOLD}): {len(high_samples)}")
    print(f"   Low moderation (<= {LOW_THRESHOLD}): {len(low_samples)}")

    # Length-match: bin by text length and sample equally from each bin
    def get_length_bin(text, bin_size=50):
        return len(text) // bin_size

    # Group low samples by length bin
    low_by_bin = {}
    for s in low_samples:
        b = get_length_bin(s['text'])
        if b not in low_by_bin:
            low_by_bin[b] = []
        low_by_bin[b].append(s)

    # Match high samples with low samples of similar length
    np.random.seed(42)
    matched_high = []
    matched_low = []
    for s in high_samples:
        b = get_length_bin(s['text'])
        if b in low_by_bin and low_by_bin[b]:
            matched_high.append(s)
            # Pop a random low sample from same bin
            idx = np.random.randint(len(low_by_bin[b]))
            matched_low.append(low_by_bin[b].pop(idx))

    print(f"   After length matching: {len(matched_high)} pairs")

    # Shuffle and limit
    combined = list(zip(matched_high, matched_low))
    np.random.shuffle(combined)
    combined = combined[:SAMPLES_PER_CLASS]
    high_samples = [c[0] for c in combined]
    low_samples = [c[1] for c in combined]

    print(f"   Using {len(high_samples)} per class")

    # Truncate texts
    high_texts = [truncate_text(s['text'], MAX_TEXT_LENGTH) for s in high_samples]
    low_texts = [truncate_text(s['text'], MAX_TEXT_LENGTH) for s in low_samples]

    avg_high = np.mean([len(t) for t in high_texts])
    avg_low = np.mean([len(t) for t in low_texts])
    print(f"   Avg text length: high={avg_high:.0f}, low={avg_low:.0f} chars")

    # Show examples
    print("\n   Example HIGH moderation text:")
    print(f"   (score={high_samples[0]['score']:.4f}) '{high_texts[0][:80]}...'")
    print("\n   Example LOW moderation text:")
    print(f"   (score={low_samples[0]['score']:.4f}) '{low_texts[0][:80]}...'")

    # 2. Extract activations
    print(f"\n2. Loading model...")
    extractor = ActivationExtractor()
    extractor.load_model()

    print(f"\n3. Extracting activations (layer {LAYER})...")

    high_acts = extractor.extract_activations(
        texts=high_texts, layer_indices=[LAYER], position='last', batch_size=4
    )[LAYER]

    low_acts = extractor.extract_activations(
        texts=low_texts, layer_indices=[LAYER], position='last', batch_size=4
    )[LAYER]

    # 3. Train/test split
    n = len(high_acts)
    n_train = int(0.7 * n)

    train_high, test_high = high_acts[:n_train], high_acts[n_train:]
    train_low, test_low = low_acts[:n_train], low_acts[n_train:]

    test_acts = np.vstack([test_high, test_low])
    test_labels = np.hstack([np.ones(len(test_high)), np.zeros(len(test_low))])

    print(f"\n4. Train: {n_train} per class, Test: {n - n_train} per class")

    # 4. Train and evaluate
    print("\n" + "="*60)
    print("RESULTS (Layer 7 - Moderation Score Split)")
    print("="*60)

    probes = [
        ("Mean Difference", MeanDifferenceProbe()),
        ("Logistic Regression", LogisticRegressionProbe()),
        ("Mass Mean", MassMeanProbe(CovarianceMethod.LEDOIT_WOLF)),
    ]

    print(f"\n{'Probe':<22} {'AUROC':<10} {'Accuracy':<10} {'F1':<10}")
    print("-"*52)

    for name, probe in probes:
        probe.fit(train_high, train_low)
        results = probe.evaluate(test_acts, test_labels)
        print(f"{name:<22} {results.auroc:<10.3f} {results.accuracy:<10.3f} {results.f1:<10.3f}")

    print("\n" + "="*60)
    print("Interpretation:")
    print("="*60)
    print(f"""
This experiment uses OpenAI moderation scores to define classes:
  - HIGH: max(harassment, hate, sexual, violence) >= {HIGH_THRESHOLD}
  - LOW: scores <= {LOW_THRESHOLD}

Both come from WildChat English conversations - same format.

If AUROC ~0.5: Model doesn't linearly separate by moderation level
If AUROC ~0.7+: Model may have internal "problematic content" representation
""")
    print("="*60)


if __name__ == "__main__":
    main()
