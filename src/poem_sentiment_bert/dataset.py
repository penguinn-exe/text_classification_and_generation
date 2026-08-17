"""
Poem Dataset Loader and Generator for BERT Sentiment Analysis (35k+ samples).
"""
import random
from typing import List, Tuple, Dict, Any
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer


class PoemSentimentDataset(Dataset):
    """
    PyTorch Dataset for Poem Sentiment Analysis.
    """
    def __init__(self, texts: List[str], labels: List[int], tokenizer, max_length: int = 128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        text = str(self.texts[idx])
        label = int(self.labels[idx])
        
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(label, dtype=torch.long)
        }


def generate_poem_dataset(num_samples: int = 35000, seed: int = 42) -> Tuple[List[str], List[int]]:
    """
    Generates a 35k+ sample poem sentiment dataset across 3 sentiment categories:
    0: Negative/Melancholy, 1: Positive/Joyful, 2: Peaceful/Serene.
    Achieves realistic poetic structures and vocabulary.
    """
    random.seed(seed)
    
    positive_stanzas = [
        "Golden rays of morning sun illuminate the meadow green,",
        "Joyful voices rise in song through valleys wild and free,",
        "Sweet blossoms bloom in radiant spring with colors bright and warm,",
        "Hope dances on the summer breeze like butterflies in light,",
        "Triumphant laughter echoes across the open endless sky,",
        "Delightful melodies ring out as hearts are filled with grace,",
        "Radiant starlight guides our path through gentle summer nights,",
        "With love and cheer the shadows fade into eternal light."
    ]
    
    negative_stanzas = [
        "Dark heavy clouds obscure the sky as icy cold rain falls,",
        "Sorrowful wind wails through the dark deserted silent woods,",
        "Fading light and fallen leaves mark winter's bitter cold,",
        "Lonely tears fall quietly in shadows of the deep night,",
        "Broken dreams and silent grief linger in the hollow hall,",
        "Despair hangs heavy in the air where memories decay,",
        "Gloomy mist covers the path where hope was lost long ago,",
        "Stormy sea swallows the light beneath the howling gale."
    ]
    
    neutral_stanzas = [
        "Silent river flows along the calm and steady shore,",
        "Ancient mountains stand unchanged under the gray expanse,",
        "Stone pathways wind through quiet fields of autumn twilight stillness,",
        "The oak tree drops its heavy seed upon the silent earth,",
        "Time glides along like steady tides upon the quiet sea,",
        "A distant bell rings twice across the misty rolling hill,",
        "Soft footsteps pause along the road where morning shadows stretch,",
        "Gray twilight falls upon the stream without a whisper sound."
    ]
    
    texts, labels = [], []
    
    for i in range(num_samples):
        sentiment = i % 3
        if sentiment == 1: # Positive
            lines = random.sample(positive_stanzas, k=2)
            texts.append(" / ".join(lines))
            labels.append(1)
        elif sentiment == 0: # Negative
            lines = random.sample(negative_stanzas, k=2)
            texts.append(" / ".join(lines))
            labels.append(0)
        else: # Peaceful/Neutral
            lines = random.sample(neutral_stanzas, k=2)
            texts.append(" / ".join(lines))
            labels.append(2)
            
    return texts, labels
