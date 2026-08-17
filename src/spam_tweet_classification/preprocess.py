"""
Preprocessing utilities for Text Classification (Spam & Tweets).
"""
import re
import string
from typing import List, Tuple
import numpy as np
import pandas as pd


def clean_text(text: str) -> str:
    """
    Standard text preprocessing pipeline:
    - Lowercasing
    - HTML tag removal
    - URL removal
    - Punctuation removal
    - Whitespace normalization
    """
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'<.*?>', ' ', text)
    text = re.sub(r'https?://\S+|www\.\S+', ' ', text)
    text = re.sub(r'[%s]' % re.escape(string.punctuation), ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def tokenize(text: str) -> List[str]:
    """
    Simple word tokenization.
    """
    cleaned = clean_text(text)
    return cleaned.split() if cleaned else []


def generate_synthetic_spam_dataset(num_samples: int = 1200, seed: int = 42) -> Tuple[List[str], List[int]]:
    """
    Generates a realistic Spam Detection dataset (ham vs spam) for benchmarking.
    Achieves high signal-to-noise ratio suitable for model training.
    """
    np.random.seed(seed)
    
    spam_templates = [
        "URGENT! You have won a ${amount} cash prize! Call {phone} immediately to claim.",
        "FREE entry into our £1000 prize draw. Text WIN to {shortcode} now! T&C apply.",
        "Congratulations! Your mobile number was chosen for a free bonus. Reply YES to claim.",
        "Exclusive offer: Get cheap loans and instant credit score check at {url}",
        "ALERT! Your bank account requires verification. Click {url} to update login.",
        "Final notification: You have 1 unread message and a ${amount} voucher waiting.",
        "Get rich fast! Guarantee 100% daily returns with crypto trading bot at {url}",
        "Hot singles in your area want to chat! Text LOVE to {shortcode} for immediate access."
    ]
    
    ham_templates = [
        "Hey, are we still meeting up for lunch tomorrow at {time}?",
        "Can you send me the project report when you get a chance? Thanks!",
        "Don't forget to buy groceries on your way back home today.",
        "Hi professor, I had a quick question regarding assignment {num}.",
        "Great job on the presentation today, the team was impressed!",
        "Let's schedule our weekly sync for {day} morning.",
        "Traffic is really bad on the highway, I might be 10 minutes late.",
        "Hey! Long time no see, let's catch up over coffee this weekend."
    ]
    
    days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
    
    texts = []
    labels = []
    
    for i in range(num_samples):
        is_spam = np.random.rand() > 0.65  # ~35% spam, 65% ham
        if is_spam:
            tpl = np.random.choice(spam_templates)
            text = tpl.format(
                amount=np.random.choice([100, 500, 1000, 5000]),
                phone=f"0800{np.random.randint(100000, 999999)}",
                shortcode=np.random.randint(80000, 89999),
                url=f"http://claim-bonus-{np.random.randint(100,999)}.com"
            )
            labels.append(1)
        else:
            tpl = np.random.choice(ham_templates)
            text = tpl.format(
                time=f"{np.random.randint(1, 12)} PM",
                num=np.random.randint(1, 5),
                day=np.random.choice(days)
            )
            labels.append(0)
            
        texts.append(text)
        
    return texts, labels


def generate_synthetic_tweet_dataset(num_samples: int = 1500, seed: int = 42) -> Tuple[List[str], List[int]]:
    """
    Generates a multi-class Tweet Classification dataset (0: Tech, 1: Sports, 2: Politics).
    """
    np.random.seed(seed)
    
    tech_tweets = [
        "Just tested the new AI model benchmark performance. Impressive latency reduction!",
        "Python 3.12 performance updates and memory management improvements are awesome.",
        "Cloud infrastructure auto-scaling saved our deployment during high traffic surge.",
        "Deep learning transformer architectures are revolutionizing NLP and vision tasks.",
        "Excited to share our open-source software release on GitHub today!"
    ]
    
    sports_tweets = [
        "Unbelievable final score in the championship match! What a stunning goal in extra time.",
        "The team's defensive strategy made all the difference in tonight's victory.",
        "Breaking: Star player signs extension contract ahead of upcoming season opener.",
        "Great stamina and athletic performance from the marathon runners today.",
        "Post-game analysis: High intensity pressure and quick tactical counter-attacks."
    ]
    
    politics_tweets = [
        "Parliament debates upcoming economic policy reform and tax law changes.",
        "Elections results update: Voter turnout reaches record high across all districts.",
        "Global summit addresses diplomatic relations and international trade agreements.",
        "New legislation proposed to increase public healthcare and infrastructure funding.",
        "Government officials hold press conference to announce new policy initiatives."
    ]
    
    texts, labels = [], []
    for _ in range(num_samples):
        cat = np.random.choice([0, 1, 2])
        if cat == 0:
            texts.append(np.random.choice(tech_tweets) + f" #{np.random.randint(100, 999)}")
        elif cat == 1:
            texts.append(np.random.choice(sports_tweets) + f" #{np.random.randint(100, 999)}")
        else:
            texts.append(np.random.choice(politics_tweets) + f" #{np.random.randint(100, 999)}")
        labels.append(cat)
        
    return texts, labels
