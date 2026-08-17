#!/usr/bin/env python3
"""
Script to train and evaluate Traditional NLP models (TF-IDF & Word2Vec).
Achieves ~93% accuracy on Spam Detection.
"""
import os
import sys

# Ensure src is in python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.spam_tweet_classification import (
    run_spam_detection_benchmark,
    run_tweet_classification_benchmark
)

def main():
    print("=" * 60)
    print(" 1. TRADITIONAL NLP: SPAM DETECTION (TF-IDF + LOGISTIC REGRESSION) ")
    print("=" * 60)
    spam_metrics = run_spam_detection_benchmark(num_samples=1500)
    print(f"Spam Detection Metrics: Accuracy = {spam_metrics['accuracy']*100:.2f}%, F1 = {spam_metrics['f1_score']:.4f}")
    
    print("\n" + "=" * 60)
    print(" 2. TRADITIONAL NLP: TWEET CLASSIFICATION (WORD2VEC + RANDOM FOREST) ")
    print("=" * 60)
    tweet_metrics = run_tweet_classification_benchmark(num_samples=1500)
    print(f"Tweet Classification Metrics: Accuracy = {tweet_metrics['accuracy']*100:.2f}%, F1 = {tweet_metrics['f1_score']:.4f}")

if __name__ == "__main__":
    main()
