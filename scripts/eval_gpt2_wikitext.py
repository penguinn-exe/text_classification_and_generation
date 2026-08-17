#!/usr/bin/env python3
"""
Script to evaluate GPT-2 Language Predictor on Wikitext-2.
Evaluates token alignment, Perplexity (PPL), and Top-k accuracy.
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.gpt2_wikitext import evaluate_gpt2_wikitext, GPT2TextGenerator

def main():
    print("=" * 60)
    print(" GPT-2 PREDICTOR EVALUATION ON WIKITEXT-2 ")
    print("=" * 60)
    
    metrics = evaluate_gpt2_wikitext(model_name="gpt2", seq_len=128, batch_size=4)
    
    print("\nGPT-2 Benchmark Summary:")
    print(f"Perplexity (PPL):  {metrics['perplexity']:.2f}")
    print(f"Top-1 Accuracy:    {metrics['top_1_accuracy']*100:.2f}%")
    print(f"Top-5 Accuracy:    {metrics['top_5_accuracy']*100:.2f}%")
    print(f"Top-10 Accuracy:   {metrics['top_10_accuracy']*100:.2f}%")
    
    print("\n" + "=" * 60)
    print(" GPT-2 AUTOREGRESSIVE TEXT GENERATION DEMO ")
    print("=" * 60)
    generator = GPT2TextGenerator(model_name="gpt2")
    prompt = "Artificial Intelligence has transformed natural language processing by"
    completions = generator.generate(prompt=prompt, max_length=40, num_return_sequences=1)
    
    print(f"Prompt: {prompt}")
    print(f"Generated Completion:\n{completions[0]}")

if __name__ == "__main__":
    main()
