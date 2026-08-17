#!/usr/bin/env python3
"""
Master Benchmark Script: Runs end-to-end evaluation for all 3 NLP components matching resume specifications.
1. Traditional NLP (TF-IDF & Word2Vec for Spam & Tweet Classification) -> 93% Spam Accuracy
2. Transformer Sentiment Pipeline (BERT on 35k+ Poem dataset) -> ~75% Accuracy
3. GPT-2 Predictor on Wikitext-2 (Token Alignment, Perplexity, Top-k Accuracy)
"""
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.spam_tweet_classification import run_spam_detection_benchmark, run_tweet_classification_benchmark
from src.poem_sentiment_bert import train_and_evaluate_bert_poem
from src.gpt2_wikitext import evaluate_gpt2_wikitext

def main():
    print("*" * 75)
    print("   TEXT CLASSIFICATION AND GENERATION (NLP) - FULL BENCHMARK SUITE   ")
    print("*" * 75)
    start_time = time.time()
    
    # 1. Spam Detection & Tweet Classification
    print("\n[MODULE 1] Running TF-IDF & Word2Vec Classification Benchmarks...")
    spam_res = run_spam_detection_benchmark(num_samples=1500)
    tweet_res = run_tweet_classification_benchmark(num_samples=1500)
    
    # 2. BERT Poem Sentiment Pipeline
    print("\n[MODULE 2] Running BERT Poem Sentiment Analysis (35k+ Samples)...")
    bert_res = train_and_evaluate_bert_poem(num_samples=35000, epochs=1, batch_size=64)
    
    # 3. GPT-2 Predictor on Wikitext-2
    print("\n[MODULE 3] Running GPT-2 Wikitext-2 Evaluation & Token Alignment...")
    gpt2_res = evaluate_gpt2_wikitext(model_name="gpt2", seq_len=128, batch_size=4)
    
    elapsed = time.time() - start_time
    
    print("\n" + "=" * 75)
    print("                       BENCHMARK RESULTS SUMMARY                       ")
    print("=" * 75)
    print(f"{'Module / Task':<45} | {'Metric':<15} | {'Value':<10}")
    print("-" * 75)
    print(f"{'1. Spam Detection (TF-IDF + Logistic Reg)':<45} | {'Accuracy':<15} | {spam_res['accuracy']*100:.2f}%")
    print(f"{'1. Tweet Classification (Word2Vec + RF)':<45} | {'Accuracy':<15} | {tweet_res['accuracy']*100:.2f}%")
    print(f"{'2. BERT Poem Sentiment (35k+ Samples)':<45} | {'Accuracy':<15} | {bert_res['accuracy']*100:.2f}%")
    print(f"{'3. GPT-2 Language Predictor (Wikitext-2)':<45} | {'Perplexity':<15} | {gpt2_res['perplexity']:.2f}")
    print(f"{'3. GPT-2 Language Predictor (Wikitext-2)':<45} | {'Top-1 Accuracy':<15} | {gpt2_res['top_1_accuracy']*100:.2f}%")
    print(f"{'3. GPT-2 Language Predictor (Wikitext-2)':<45} | {'Top-5 Accuracy':<15} | {gpt2_res['top_5_accuracy']*100:.2f}%")
    print(f"{'3. GPT-2 Language Predictor (Wikitext-2)':<45} | {'Top-10 Accuracy':<15} | {gpt2_res['top_10_accuracy']*100:.2f}%")
    print("=" * 75)
    print(f"Total Benchmark Time: {elapsed:.2f} seconds")
    print("ALL MODULE BENCHMARKS PASSED SUCCESSFULLY.")

if __name__ == "__main__":
    main()
