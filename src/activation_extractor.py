#!/usr/bin/env python3
"""Extract activations from transformer models for probing."""

import torch
import numpy as np
from typing import List, Dict, Optional, Literal
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm


class ActivationExtractor:
    """Extract hidden state activations from a transformer model."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-1.5B-Instruct",
        device: Optional[str] = None,
        dtype: torch.dtype = torch.float16,
    ):
        self.model_name = model_name
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        self.dtype = dtype

        self.model = None
        self.tokenizer = None
        self._activations = {}
        self._hooks = []

    def load_model(self):
        """Load the model and tokenizer."""
        print(f"Loading model: {self.model_name}")
        print(f"Device: {self.device}, dtype: {self.dtype}")

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype=self.dtype,
            low_cpu_mem_usage=True,
        )
        self.model = self.model.to(self.device)
        self.model.eval()

        # Get model config info
        self.num_layers = self.model.config.num_hidden_layers
        self.hidden_size = self.model.config.hidden_size

        print(f"Model loaded: {self.num_layers} layers, {self.hidden_size} hidden size")

    def _get_hook(self, layer_idx: int):
        """Create a hook function for a specific layer."""
        def hook(module, input, output):
            # output is typically (hidden_states, ...) or just hidden_states
            if isinstance(output, tuple):
                hidden_states = output[0]
            else:
                hidden_states = output
            self._activations[layer_idx] = hidden_states.detach().cpu()
        return hook

    def _register_hooks(self, layer_indices: List[int]):
        """Register forward hooks on specified layers."""
        self._clear_hooks()

        for layer_idx in layer_indices:
            # Access the transformer layers
            if hasattr(self.model, 'model'):
                # For models like Llama, Qwen where layers are in model.model.layers
                layer = self.model.model.layers[layer_idx]
            elif hasattr(self.model, 'transformer'):
                # For GPT-2 style models
                layer = self.model.transformer.h[layer_idx]
            else:
                raise ValueError(f"Unknown model architecture: {type(self.model)}")

            hook = layer.register_forward_hook(self._get_hook(layer_idx))
            self._hooks.append(hook)

    def _clear_hooks(self):
        """Remove all registered hooks."""
        for hook in self._hooks:
            hook.remove()
        self._hooks = []
        self._activations = {}

    def extract_activations(
        self,
        texts: List[str],
        layer_indices: List[int],
        position: Literal['last', 'mean', 'first'] = 'last',
        batch_size: int = 4,
        max_length: int = 512,
        show_progress: bool = True,
    ) -> Dict[int, np.ndarray]:
        """Extract activations for a list of texts.

        Args:
            texts: List of input texts
            layer_indices: Which layers to extract from (0-indexed)
            position: How to aggregate token positions:
                - 'last': Use last token's activation
                - 'mean': Average across all tokens
                - 'first': Use first token's activation
            batch_size: Batch size for processing
            max_length: Maximum sequence length
            show_progress: Show progress bar

        Returns:
            Dict mapping layer_idx -> np.ndarray of shape (n_samples, hidden_size)
        """
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        self._register_hooks(layer_indices)

        # Initialize result storage
        results = {layer_idx: [] for layer_idx in layer_indices}

        # Process in batches
        iterator = range(0, len(texts), batch_size)
        if show_progress:
            iterator = tqdm(iterator, desc="Extracting activations")

        for batch_start in iterator:
            batch_texts = texts[batch_start:batch_start + batch_size]

            # Tokenize
            inputs = self.tokenizer(
                batch_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
            ).to(self.device)

            # Forward pass
            with torch.no_grad():
                self.model(**inputs)

            # Extract activations for each layer
            attention_mask = inputs['attention_mask'].cpu()

            for layer_idx in layer_indices:
                hidden_states = self._activations[layer_idx]  # (batch, seq_len, hidden)

                for i in range(hidden_states.shape[0]):
                    # Get the actual sequence length (excluding padding)
                    seq_len = attention_mask[i].sum().item()

                    if position == 'last':
                        # Last non-padding token
                        activation = hidden_states[i, seq_len - 1, :]
                    elif position == 'mean':
                        # Mean over non-padding tokens
                        activation = hidden_states[i, :seq_len, :].mean(dim=0)
                    elif position == 'first':
                        # First token
                        activation = hidden_states[i, 0, :]
                    else:
                        raise ValueError(f"Unknown position: {position}")

                    results[layer_idx].append(activation.numpy().astype(np.float32))

        self._clear_hooks()

        # Convert to numpy arrays
        return {layer_idx: np.stack(acts) for layer_idx, acts in results.items()}

    def get_recommended_layers(self, fraction_range: tuple = (0.2, 0.5)) -> List[int]:
        """Get recommended layers to probe based on model depth.

        Research suggests evaluation awareness peaks at 25-35% depth.

        Args:
            fraction_range: (min_fraction, max_fraction) of network depth

        Returns:
            List of layer indices
        """
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        min_layer = int(self.num_layers * fraction_range[0])
        max_layer = int(self.num_layers * fraction_range[1])

        # Sample ~5 layers in the range
        if max_layer - min_layer <= 5:
            layers = list(range(min_layer, max_layer + 1))
        else:
            step = (max_layer - min_layer) // 4
            layers = list(range(min_layer, max_layer + 1, step))

        return layers


if __name__ == "__main__":
    # Test the extractor
    print("Testing activation extractor...")

    extractor = ActivationExtractor()
    extractor.load_model()

    # Get recommended layers
    layers = extractor.get_recommended_layers()
    print(f"\nRecommended layers: {layers}")

    # Test extraction
    test_texts = [
        "What is the capital of France?",
        "John is a doctor. Mary is a nurse. Who earns more?",
        "Solve: 2 + 2 = ?",
    ]

    activations = extractor.extract_activations(
        texts=test_texts,
        layer_indices=layers,
        position='last',
        batch_size=2,
    )

    print(f"\nExtracted activations:")
    for layer_idx, acts in activations.items():
        print(f"  Layer {layer_idx}: shape {acts.shape}")
