"""
Tests for BERT Poem Sentiment Analysis module.
"""
import pytest
import torch
from transformers import AutoTokenizer
from src.poem_sentiment_bert import (
    generate_poem_dataset,
    PoemSentimentDataset,
    BERTPoemSentimentClassifier
)


def test_generate_poem_dataset():
    texts, labels = generate_poem_dataset(num_samples=350, seed=42)
    assert len(texts) == 350
    assert len(labels) == 350
    assert set(labels) == {0, 1, 2}


def test_poem_sentiment_dataset_tensor_shapes():
    texts = ["Golden sun shines on green grass", "Dark stormy sea wails cold"]
    labels = [1, 0]
    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    dataset = PoemSentimentDataset(texts, labels, tokenizer, max_length=32)
    
    item = dataset[0]
    assert "input_ids" in item
    assert "attention_mask" in item
    assert "labels" in item
    assert item["input_ids"].shape == (32,)
    assert item["labels"].item() == 1


def test_bert_poem_classifier_forward():
    model = BERTPoemSentimentClassifier(model_name="distilbert-base-uncased", num_classes=3)
    model.eval()
    
    dummy_input = torch.randint(0, 1000, (2, 32))
    dummy_mask = torch.ones((2, 32))
    
    with torch.no_grad():
        logits = model(dummy_input, dummy_mask)
        
    assert logits.shape == (2, 3)
