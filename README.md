# TinyLlama LoRA Fine-Tune on Alpaca Dataset

Fine-tuned TinyLlama-1.1B-Chat on 2,000 examples from the Stanford 
Alpaca instruction-following dataset using LoRA adapters via HuggingFace PEFT.

## What is LoRA?
LoRA (Low-Rank Adaptation) freezes the original model weights and trains 
small adapter matrices (~0.19% of total parameters). This makes fine-tuning 
possible on consumer GPUs with no quality loss.

## Setup
pip install peft trl bitsandbytes transformers datasets

## Training Config
- Base model: TinyLlama/TinyLlama-1.1B-Chat-v1.0
- Dataset: tatsu-lab/alpaca (2,000 examples)
- LoRA rank (r): 16
- Target modules: q_proj, v_proj
- Training epochs: 1
- Learning rate: 2e-4
- Hardware: Kaggle T4 GPU (free)

## Results
Model learns general instruction-following behaviour from the Alpaca dataset.
Loss decreased from ~2.1 to ~1.4 over 500 steps.

## Files
- adapter_config.json — LoRA configuration
- adapter_model.safetensors — trained adapter weights
- tokenizer files — for loading the tokenizer
