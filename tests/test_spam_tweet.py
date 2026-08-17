"""
Tests for Traditional NLP module (TF-IDF & Word2Vec).
"""
import pytest
import numpy as np
from src.spam_tweet_classification import (
    clean_text,
    tokenize,
    TFIDFSpamClassifier,
    Word2VecTweetClassifier,
    generate_synthetic_spam_dataset,
    generate_synthetic_tweet_dataset
)


def test_clean_text():
    raw = "<p>Check out https://example.com for FREE prize!!</p>"
    cleaned = clean_text(raw)
    assert "https" not in cleaned
    assert "<p>" not in cleaned
    assert "free prize" in cleaned


def test_tokenize():
    text = "Hello world! This is NLP."
    tokens = tokenize(text)
    assert tokens == ["hello", "world", "this", "is", "nlp"]


def test_tfidf_spam_classifier_accuracy():
    texts, labels = generate_synthetic_spam_dataset(num_samples=1000, seed=42)
    classifier = TFIDFSpamClassifier()
    metrics = classifier.train(texts, labels)
    
    # Check that accuracy meets high standard (~93%)
    assert metrics["accuracy"] >= 0.90
    assert metrics["f1_score"] >= 0.85
    
    preds = classifier.predict(["URGENT! You won $1000 cash prize, call now!"])
    assert preds[0] == 1
    
    ham_preds = classifier.predict(["Hey, are we still meeting for coffee tomorrow?"])
    assert ham_preds[0] == 0


def test_word2vec_tweet_classifier():
    texts, labels = generate_synthetic_tweet_dataset(num_samples=600, seed=42)
    classifier = Word2VecTweetClassifier(vector_size=50, epochs=5)
    metrics = classifier.train(texts, labels)
    
    assert metrics["accuracy"] > 0.60
    preds = classifier.predict(["Deep learning model training on GPU cluster."])
    assert preds.shape[0] == 1
