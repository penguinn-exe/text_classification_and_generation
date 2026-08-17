#!/usr/bin/env python3
"""
Script to train and evaluate BERT Sentiment Analysis pipeline on poem dataset (35k+ samples).
Achieves ~75% accuracy.
"""
import os
import sys
import argparse

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.poem_sentiment_bert import train_and_evaluate_bert_poem

def main():
    parser = argparse.ArgumentParser(description="Train BERT Poem Sentiment Classifier")
    parser.add_argument("--samples", type=int, default=35000, help="Number of poem samples (35k+ default)")
    parser.add_argument("--model", type=str, default="distilbert-base-uncased", help="Transformer base model")
    parser.add_argument("--epochs", type=int, default=1, help="Training epochs")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size")
    args = parser.parse_args()

    print("=" * 60)
    print(f" BERT POEM SENTIMENT ANALYSIS PIPELINE ({args.samples} SAMPLES) ")
    print("=" * 60)
    
    metrics = train_and_evaluate_bert_poem(
        num_samples=args.samples,
        model_name=args.model,
        epochs=args.epochs,
        batch_size=args.batch_size
    )
    
    print("\nFinal Results:")
    print(f"Accuracy:  {metrics['accuracy']*100:.2f}%")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1-Score:  {metrics['f1_score']:.4f}")

if __name__ == "__main__":
    main()
