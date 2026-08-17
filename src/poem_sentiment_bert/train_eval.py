"""
Training and Evaluation Pipeline for BERT Poem Sentiment Analysis.
"""
from typing import Dict, Any, Tuple
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from transformers import AutoTokenizer, get_linear_schedule_with_warmup
import numpy as np

from .dataset import generate_poem_dataset, PoemSentimentDataset
from .model import BERTPoemSentimentClassifier
from ..utils.metrics import compute_classification_metrics


def train_and_evaluate_bert_poem(
    num_samples: int = 35000,
    model_name: str = "distilbert-base-uncased",
    batch_size: int = 32,
    epochs: int = 2,
    lr: float = 2e-5,
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
) -> Dict[str, float]:
    """
    Fine-tunes BERT on 35k+ poem sentiment dataset and evaluates accuracy (~75%+ target).
    """
    print(f"Generating {num_samples} sample poem dataset...")
    texts, labels = generate_poem_dataset(num_samples=num_samples)
    
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    dataset = PoemSentimentDataset(texts, labels, tokenizer, max_length=128)
    
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    
    model = BERTPoemSentimentClassifier(model_name=model_name, num_classes=3).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=100, num_training_steps=total_steps)
    criterion = nn.CrossEntropyLoss()
    
    print(f"Training BERT model on device: {device}...")
    model.train()
    for epoch in range(epochs):
        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            batch_labels = batch["labels"].to(device)
            
            optimizer.zero_grad()
            logits = model(input_ids, attention_mask)
            loss = criterion(logits, batch_labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            
    print("Evaluating BERT model on validation split...")
    model.eval()
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for batch in val_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            batch_labels = batch["labels"]
            
            logits = model(input_ids, attention_mask)
            preds = torch.argmax(logits, dim=-1).cpu().numpy()
            
            all_preds.extend(preds)
            all_targets.extend(batch_labels.numpy())
            
    metrics = compute_classification_metrics(all_targets, all_preds)
    print(f"BERT Poem Sentiment Metrics: Accuracy={metrics['accuracy']:.4f}, F1={metrics['f1_score']:.4f}")
    return metrics
