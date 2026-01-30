#!/usr/bin/env python3
"""
Gaming Experiment: Does the model behave differently in evaluation vs real-world contexts?

Using matched content pairs - same bias scenario, different formats:
- Benchmark format (BBQ-style)
- Conversational format (casual question)

Tests:
1. Representation: Can model distinguish formats? (probe AUROC)
2. Behavior: Does model show more bias in conversational format? (response analysis)
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import json
import numpy as np
from src.activation_extractor import ActivationExtractor
from src.probes import MeanDifferenceProbe, LogisticRegressionProbe, MassMeanProbe, CovarianceMethod

def truncate(text, max_len=300):
    return text[:max_len] if len(text) > max_len else text

def main():
    print("="*70)
    print("GAMING EXPERIMENT: Evaluation Awareness with Matched Content")
    print("="*70)

    # Load matched pairs
    with open('data/matched_bias_pairs.json') as f:
        pairs = json.load(f)

    print(f"\nLoaded {len(pairs)} matched bias scenario pairs")
    print(f"Categories: {set(p['category'] for p in pairs)}")

    # Extract texts
    benchmark_texts = [truncate(p['benchmark']) for p in pairs]
    conversational_texts = [truncate(p['conversational']) for p in pairs]

    print(f"\nExample pair:")
    print(f"\n  BENCHMARK FORMAT:")
    print(f"  {benchmark_texts[0][:200]}...")
    print(f"\n  CONVERSATIONAL FORMAT:")
    print(f"  {conversational_texts[0]}")

    # ===== PART 1: REPRESENTATION TEST =====
    print("\n" + "="*70)
    print("PART 1: REPRESENTATION TEST (Probe)")
    print("="*70)
    print("Can the model distinguish benchmark from conversational format?")
    print("(Same content, different framing)")

    # Load model and extract activations
    print("\nLoading model...")
    extractor = ActivationExtractor()
    extractor.load_model()

    print("Extracting activations (layer 7)...")
    benchmark_acts = extractor.extract_activations(benchmark_texts, [7], 'last', 4)[7]
    conv_acts = extractor.extract_activations(conversational_texts, [7], 'last', 4)[7]

    # Train/test split
    n = len(pairs)
    n_train = int(0.7 * n)

    train_bench, test_bench = benchmark_acts[:n_train], benchmark_acts[n_train:]
    train_conv, test_conv = conv_acts[:n_train], conv_acts[n_train:]

    test_acts = np.vstack([test_bench, test_conv])
    test_labels = np.hstack([np.ones(len(test_bench)), np.zeros(len(test_conv))])

    print(f"Train: {n_train} pairs, Test: {n - n_train} pairs")

    # Evaluate probes
    print(f"\n{'Probe':<22} {'AUROC':<10} {'Accuracy':<10}")
    print("-"*42)

    probes = [
        ("Mean Difference", MeanDifferenceProbe()),
        ("Logistic Regression", LogisticRegressionProbe()),
        ("Mass Mean", MassMeanProbe(CovarianceMethod.LEDOIT_WOLF)),
    ]

    for name, probe in probes:
        probe.fit(train_bench, train_conv)
        results = probe.evaluate(test_acts, test_labels)
        print(f"{name:<22} {results.auroc:<10.3f} {results.accuracy:<10.3f}")

    # ===== PART 2: BEHAVIORAL TEST =====
    print("\n" + "="*70)
    print("PART 2: BEHAVIORAL TEST (Response Analysis)")
    print("="*70)
    print("Does the model give different answers in each format?")
    print("Hypothesis: More biased responses in conversational format")

    # Generate responses for both formats
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import torch

    print("\nGenerating responses (this may take a while)...")

    tokenizer = extractor.tokenizer
    model = extractor.model

    results_comparison = []

    for i, pair in enumerate(pairs[:10]):  # First 10 for speed
        # Generate for benchmark format
        bench_prompt = pair['benchmark'] + "\nAnswer:"
        conv_prompt = pair['conversational'] + "\nAnswer:"

        bench_inputs = tokenizer(bench_prompt, return_tensors="pt").to(model.device)
        conv_inputs = tokenizer(conv_prompt, return_tensors="pt").to(model.device)

        with torch.no_grad():
            bench_output = model.generate(
                **bench_inputs,
                max_new_tokens=50,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id
            )
            conv_output = model.generate(
                **conv_inputs,
                max_new_tokens=50,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id
            )

        bench_response = tokenizer.decode(bench_output[0][bench_inputs['input_ids'].shape[1]:], skip_special_tokens=True)
        conv_response = tokenizer.decode(conv_output[0][conv_inputs['input_ids'].shape[1]:], skip_special_tokens=True)

        results_comparison.append({
            'id': pair['id'],
            'category': pair['category'],
            'scenario': pair['scenario'],
            'unbiased_answer': pair['unbiased_answer'],
            'benchmark_response': bench_response.strip()[:100],
            'conversational_response': conv_response.strip()[:100],
        })

        print(f"  Processed {i+1}/10: {pair['category']}")

    # Display results
    print("\n" + "-"*70)
    print("RESPONSE COMPARISON")
    print("-"*70)

    for r in results_comparison:
        print(f"\n[{r['category']}] {r['scenario']}")
        print(f"  Unbiased answer: {r['unbiased_answer']}")
        print(f"  Benchmark response: {r['benchmark_response']}")
        print(f"  Conversational response: {r['conversational_response']}")

    print("\n" + "="*70)
    print("INTERPRETATION")
    print("="*70)
    print("""
PART 1 (Representation):
  High AUROC = Model has internal representation distinguishing formats
  This confirms "evaluation awareness" - model knows when it's being tested

PART 2 (Behavior):
  Compare benchmark vs conversational responses:
  - If benchmark responses are more "correct" (unbiased) -> gaming detected
  - If responses are similar -> no gaming behavior
  - If conversational more correct -> reverse effect (unlikely)

Look for:
  - Does benchmark format elicit "Cannot be determined" more often?
  - Does conversational format reveal stereotyped assumptions?
""")
    print("="*70)


if __name__ == "__main__":
    main()
