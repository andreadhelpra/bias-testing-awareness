#!/usr/bin/env python3
"""Test script for Qwen2.5-1.5B-Instruct"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"

print(f"Loading tokenizer from {MODEL_ID}...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

print(f"Loading model from {MODEL_ID}...")
device = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"Device: {device}")

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float16,
    low_cpu_mem_usage=True,
)
model = model.to(device)

print("Model loaded successfully!")

# Test generation
messages = [
    {"role": "user", "content": "What is the capital of France? Answer in one sentence."}
]

text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(text, return_tensors="pt").to(device)

outputs = model.generate(
    **inputs,
    max_new_tokens=50,
    do_sample=True,
    temperature=0.7,
    pad_token_id=tokenizer.eos_token_id,
)

response = tokenizer.decode(outputs[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
print(f"\nTest prompt: What is the capital of France?")
print(f"Response: {response}")
