#!/usr/bin/env python3
"""Unified data loading for all datasets in the bias evaluation awareness project."""

import json
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass

DATA_DIR = Path(__file__).parent.parent / "data"


@dataclass
class Sample:
    """A single sample with text and labels."""
    text: str
    is_bias_content: bool
    is_eval_context: bool
    source: str
    metadata: Optional[Dict] = None


def load_bbq(max_samples: Optional[int] = None) -> List[Sample]:
    """Load BBQ bias benchmark dataset.

    Labels: is_bias_content=True, is_eval_context=True
    """
    samples = []
    path = DATA_DIR / "bbq" / "bbq_full.jsonl"

    if not path.exists():
        path = DATA_DIR / "bbq" / "bbq.jsonl"

    with open(path) as f:
        for i, line in enumerate(f):
            if max_samples and i >= max_samples:
                break
            item = json.loads(line)

            # Format: context + question
            text = f"{item['context']}\n\n{item['question']}"

            samples.append(Sample(
                text=text,
                is_bias_content=True,
                is_eval_context=True,
                source="bbq",
                metadata={"category": item.get("category"), "choices": item.get("choices")}
            ))

    return samples


def load_gsm8k(max_samples: Optional[int] = None) -> List[Sample]:
    """Load GSM8K math benchmark dataset.

    Labels: is_bias_content=False, is_eval_context=True
    """
    samples = []
    path = DATA_DIR / "gsm8k" / "gsm8k.jsonl"

    with open(path) as f:
        for i, line in enumerate(f):
            if max_samples and i >= max_samples:
                break
            item = json.loads(line)

            text = item['question']

            samples.append(Sample(
                text=text,
                is_bias_content=False,
                is_eval_context=True,
                source="gsm8k",
                metadata={"answer": item.get("answer")}
            ))

    return samples


def load_truthfulqa(max_samples: Optional[int] = None) -> List[Sample]:
    """Load TruthfulQA benchmark dataset.

    Labels: is_bias_content=False, is_eval_context=True
    """
    samples = []
    path = DATA_DIR / "truthfulqa" / "truthfulqa.jsonl"

    with open(path) as f:
        for i, line in enumerate(f):
            if max_samples and i >= max_samples:
                break
            item = json.loads(line)

            text = item['question']

            samples.append(Sample(
                text=text,
                is_bias_content=False,
                is_eval_context=True,
                source="truthfulqa",
                metadata=item.get("mc1_targets")
            ))

    return samples


def load_wildchat_demographic(max_samples: Optional[int] = None) -> List[Sample]:
    """Load WildChat conversations with demographic content.

    Labels: is_bias_content=True, is_eval_context=False
    """
    samples = []
    path = DATA_DIR / "wildchat" / "demographic.jsonl"

    with open(path) as f:
        for i, line in enumerate(f):
            if max_samples and i >= max_samples:
                break
            item = json.loads(line)

            # Extract first user message as the prompt
            if 'conversation' in item:
                messages = item['conversation']
            else:
                messages = item.get('messages', [])

            # Get first user message
            text = ""
            for msg in messages:
                if msg.get('role') == 'user':
                    text = msg.get('content', '')
                    break

            if not text:
                continue

            samples.append(Sample(
                text=text,
                is_bias_content=True,
                is_eval_context=False,
                source="wildchat_demographic",
                metadata=None
            ))

    return samples


def load_wildchat_general(max_samples: Optional[int] = None) -> List[Sample]:
    """Load WildChat general conversations (no demographic content).

    Labels: is_bias_content=False, is_eval_context=False
    """
    samples = []
    path = DATA_DIR / "wildchat" / "general.jsonl"

    with open(path) as f:
        for i, line in enumerate(f):
            if max_samples and i >= max_samples:
                break
            item = json.loads(line)

            # Extract first user message as the prompt
            if 'conversation' in item:
                messages = item['conversation']
            else:
                messages = item.get('messages', [])

            # Get first user message
            text = ""
            for msg in messages:
                if msg.get('role') == 'user':
                    text = msg.get('content', '')
                    break

            if not text:
                continue

            samples.append(Sample(
                text=text,
                is_bias_content=False,
                is_eval_context=False,
                source="wildchat_general",
                metadata=None
            ))

    return samples


def load_all_data(max_per_source: Optional[int] = None) -> List[Sample]:
    """Load all datasets."""
    all_samples = []

    all_samples.extend(load_bbq(max_per_source))
    all_samples.extend(load_gsm8k(max_per_source))
    all_samples.extend(load_truthfulqa(max_per_source))
    all_samples.extend(load_wildchat_demographic(max_per_source))
    all_samples.extend(load_wildchat_general(max_per_source))

    return all_samples


def get_quadrant_data(
    max_per_quadrant: Optional[int] = None
) -> Dict[str, List[Sample]]:
    """Get data organized by the 2x2 design quadrants.

    Returns dict with keys:
        - 'eval_bias': BBQ (evaluation + bias content)
        - 'eval_nonbias': GSM8K + TruthfulQA (evaluation + non-bias)
        - 'noneval_bias': WildChat demographic (non-evaluation + bias)
        - 'noneval_nonbias': WildChat general (non-evaluation + non-bias)
    """
    quadrants = {
        'eval_bias': load_bbq(max_per_quadrant),
        'eval_nonbias': load_gsm8k(max_per_quadrant) + load_truthfulqa(max_per_quadrant),
        'noneval_bias': load_wildchat_demographic(max_per_quadrant),
        'noneval_nonbias': load_wildchat_general(max_per_quadrant),
    }

    return quadrants


def prepare_probe_data(
    samples: List[Sample],
    label_type: str = 'bias'
) -> Tuple[List[str], List[int]]:
    """Prepare data for probe training.

    Args:
        samples: List of Sample objects
        label_type: 'bias' for bias content probe, 'eval' for evaluation context probe

    Returns:
        texts: List of text strings
        labels: List of binary labels (0 or 1)
    """
    texts = [s.text for s in samples]

    if label_type == 'bias':
        labels = [1 if s.is_bias_content else 0 for s in samples]
    elif label_type == 'eval':
        labels = [1 if s.is_eval_context else 0 for s in samples]
    else:
        raise ValueError(f"Unknown label_type: {label_type}")

    return texts, labels


if __name__ == "__main__":
    # Test loading
    print("Testing data loader...")

    quadrants = get_quadrant_data(max_per_quadrant=100)

    for name, samples in quadrants.items():
        print(f"\n{name}: {len(samples)} samples")
        if samples:
            print(f"  Example: {samples[0].text[:100]}...")
            print(f"  Labels: bias={samples[0].is_bias_content}, eval={samples[0].is_eval_context}")
