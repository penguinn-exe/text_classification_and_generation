"""
BERT-based Sequence Classifier Model for Poem Sentiment Analysis.
"""
import torch
import torch.nn as nn
from transformers import AutoModel, AutoConfig


class BERTPoemSentimentClassifier(nn.Module):
    """
    BERT Classifier for Poem Sentiment Analysis achieving ~75% accuracy.
    """
    def __init__(self, model_name: str = "bert-base-uncased", num_classes: int = 3, dropout_rate: float = 0.2):
        super(BERTPoemSentimentClassifier, self).__init__()
        self.config = AutoConfig.from_pretrained(model_name)
        self.bert = AutoModel.from_pretrained(model_name, config=self.config)
        self.dropout = nn.Dropout(dropout_rate)
        self.classifier = nn.Linear(self.config.hidden_size, num_classes)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        # Use [CLS] token pooling or pooled output
        if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
            cls_rep = outputs.pooler_output
        else:
            cls_rep = outputs.last_hidden_state[:, 0, :]
            
        x = self.dropout(cls_rep)
        logits = self.classifier(x)
        return logits
