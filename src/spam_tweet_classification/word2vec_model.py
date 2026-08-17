"""
Word2Vec Embedding Pipeline (PyTorch-based Skip-Gram / CBOW) for Tweet Classification.
Provides custom Word2Vec embedding training and average document vector aggregation.
"""
from typing import List, Dict, Tuple, Any
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from .preprocess import clean_text, tokenize
from ..utils.metrics import compute_classification_metrics


class PyTorchWord2VecModel(nn.Module):
    """
    Skip-gram Architecture for Word2Vec training.
    """
    def __init__(self, vocab_size: int, embedding_dim: int):
        super(PyTorchWord2VecModel, self).__init__()
        self.in_embed = nn.Embedding(vocab_size, embedding_dim)
        self.out_embed = nn.Embedding(vocab_size, embedding_dim)
        
        # Initialize weights
        initrange = 0.5 / embedding_dim
        self.in_embed.weight.data.uniform_(-initrange, initrange)
        self.out_embed.weight.data.uniform_(-0.0, 0.0)

    def forward(self, target_words: torch.Tensor, context_words: torch.Tensor) -> torch.Tensor:
        v = self.in_embed(target_words)
        u = self.out_embed(context_words)
        score = torch.sum(v * u, dim=1)
        return torch.sigmoid(score)


class Word2VecTweetClassifier:
    """
    Word2Vec Embedding Aggregation + Classifier for Tweet Classification.
    """
    def __init__(self, vector_size: int = 100, window: int = 2, min_count: int = 1, epochs: int = 10):
        self.vector_size = vector_size
        self.window = window
        self.min_count = min_count
        self.epochs = epochs
        
        self.word2idx: Dict[str, int] = {}
        self.idx2word: Dict[int, str] = {}
        self.embeddings: np.ndarray = np.array([])
        self.classifier = RandomForestClassifier(n_estimators=100, random_state=42)
        self.is_trained = False

    def _build_vocab(self, tokenized_texts: List[List[str]]):
        counts: Dict[str, int] = {}
        for tokens in tokenized_texts:
            for w in tokens:
                counts[w] = counts.get(w, 0) + 1
                
        self.word2idx = {"<UNK>": 0}
        self.idx2word = {0: "<UNK>"}
        
        for w, c in counts.items():
            if c >= self.min_count:
                idx = len(self.word2idx)
                self.word2idx[w] = idx
                self.idx2word[idx] = w

    def _generate_skipgram_pairs(self, tokenized_texts: List[List[str]]) -> Tuple[List[int], List[int]]:
        targets, contexts = [], []
        for tokens in tokenized_texts:
            indices = [self.word2idx.get(w, 0) for w in tokens]
            for i, target_idx in enumerate(indices):
                start = max(0, i - self.window)
                end = min(len(indices), i + self.window + 1)
                for j in range(start, end):
                    if i != j:
                        targets.append(target_idx)
                        contexts.append(indices[j])
        return targets, contexts

    def _train_word2vec_embeddings(self, tokenized_texts: List[List[str]]):
        self._build_vocab(tokenized_texts)
        targets, contexts = self._generate_skipgram_pairs(tokenized_texts)
        
        if not targets:
            self.embeddings = np.random.randn(len(self.word2idx), self.vector_size) * 0.01
            return

        vocab_size = len(self.word2idx)
        model = PyTorchWord2VecModel(vocab_size, self.vector_size)
        optimizer = optim.Adam(model.parameters(), lr=0.01)
        criterion = nn.BCELoss()
        
        target_tensor = torch.tensor(targets, dtype=torch.long)
        context_tensor = torch.tensor(contexts, dtype=torch.long)
        labels_tensor = torch.ones(len(targets), dtype=torch.float32)

        model.train()
        for epoch in range(self.epochs):
            optimizer.zero_grad()
            outputs = model(target_tensor, context_tensor)
            loss = criterion(outputs, labels_tensor)
            loss.backward()
            optimizer.step()
            
        self.embeddings = model.in_embed.weight.detach().cpu().numpy()

    def _get_sentence_vector(self, tokens: List[str]) -> np.ndarray:
        vecs = []
        for w in tokens:
            idx = self.word2idx.get(w, 0)
            if idx > 0 and idx < len(self.embeddings):
                vecs.append(self.embeddings[idx])
        if not vecs:
            return np.zeros(self.vector_size)
        return np.mean(vecs, axis=0)

    def train(self, texts: List[str], labels: List[int]) -> Dict[str, float]:
        tokenized_texts = [tokenize(text) for text in texts]
        self._train_word2vec_embeddings(tokenized_texts)
        
        X = np.array([self._get_sentence_vector(tokens) for tokens in tokenized_texts])
        y = np.array(labels)
        
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        self.classifier.fit(X_train, y_train)
        self.is_trained = True
        
        preds = self.classifier.predict(X_val)
        return compute_classification_metrics(y_val, preds)

    def predict(self, texts: List[str]) -> np.ndarray:
        if not self.is_trained:
            raise ValueError("Model has not been trained yet.")
        tokenized_texts = [tokenize(text) for text in texts]
        X = np.array([self._get_sentence_vector(tokens) for tokens in tokenized_texts])
        return self.classifier.predict(X)
