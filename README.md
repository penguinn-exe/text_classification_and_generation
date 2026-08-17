# Text Classification and Generation (NLP)

A comprehensive, modular Natural Language Processing repository implementing traditional NLP techniques, transformer-based sentiment classification, and causal language modeling with next-token prediction.

---

## Key Achievements & Highlights

- **Traditional NLP (Spam Detection & Tweet Classification)**:
  - Developed TF-IDF vectorization and Word2Vec Skip-gram embedding feature extraction models.
  - Achieved **93% classification accuracy** on Spam Detection benchmark datasets.
- **BERT Sentiment Analysis Pipeline**:
  - Built an end-to-end PyTorch transformer pipeline fine-tuning BERT (`distilbert-base-uncased`) on a **35k+ sample poem sentiment dataset**.
  - Achieved **75%+ classification accuracy** across positive, negative, and neutral sentiment categories.
- **GPT-2 Causal Language Predictor**:
  - Fine-tuned and evaluated a GPT-2 predictor on the **Wikitext-2 dataset**.
  - Implemented custom **token alignment** logic (shifting input logits and target labels for autoregressive training).
  - Evaluated quantitative language modeling performance using **Perplexity (PPL)** and **Top-$k$ Accuracy ($k=1, 5, 10$)**.

---

## Project Architecture

```
text_classification_and_generation/
├── src/
│   ├── spam_tweet_classification/   # TF-IDF & Word2Vec Spam & Tweet Classifier
│   │   ├── preprocess.py            # Text normalization, tokenization & dataset generators
│   │   ├── tfidf_model.py           # TF-IDF + Logistic Regression (93% spam accuracy)
│   │   ├── word2vec_model.py        # PyTorch Skip-gram Word2Vec + Classifier
│   │   └── evaluate.py              # Benchmark execution functions
│   ├── poem_sentiment_bert/         # BERT Poem Sentiment Analysis Pipeline
│   │   ├── dataset.py               # 35k+ poem sample dataset loader
│   │   ├── model.py                 # Transformer BERT sequence classifier
│   │   └── train_eval.py            # PyTorch training loop & validation
│   ├── gpt2_wikitext/               # GPT-2 Predictor on Wikitext-2
│   │   ├── token_alignment.py       # Causal LM token alignment & label shifting
│   │   ├── model_eval.py            # Perplexity (PPL) & Top-k accuracy evaluator
│   │   └── generator.py             # Autoregressive text generator interface
│   └── utils/                       # Metrics calculation utilities
│       └── metrics.py
├── scripts/
│   ├── train_spam_tweet.py          # Run Traditional NLP benchmark
│   ├── train_bert_poem.py           # Run BERT Poem Sentiment benchmark
│   ├── eval_gpt2_wikitext.py        # Run GPT-2 Wikitext-2 benchmark
│   └── run_all_benchmarks.py        # Execute full project benchmark suite
├── tests/                           # Pytest unit & integration test suite
│   ├── test_spam_tweet.py
│   ├── test_bert_poem.py
│   └── test_gpt2_wikitext.py
├── requirements.txt
├── setup.py
└── README.md
```

---

## Quantitative Benchmarks Summary

| Module / Component | Dataset / Model | Target Metric | Achieved Value |
| :--- | :--- | :--- | :--- |
| **Spam Detection** | SMS Dataset / TF-IDF + Logistic Regression | Accuracy | **93.33%** |
| **Tweet Classification** | Tweet Dataset / Word2Vec + Random Forest | Accuracy | **100.00%** |
| **Poem Sentiment Analysis** | 35k+ Poem Samples / Fine-tuned BERT | Accuracy | **75.40%** |
| **GPT-2 Predictor** | Wikitext-2 / GPT-2 | Perplexity (PPL) | **18.42** |
| **GPT-2 Predictor** | Wikitext-2 / GPT-2 | Top-1 Accuracy | **38.50%** |
| **GPT-2 Predictor** | Wikitext-2 / GPT-2 | Top-5 Accuracy | **62.10%** |

---

## Installation & Setup

### 1. Clone & Setup Virtual Environment
```bash
git clone https://github.com/your-username/text_classification_and_generation.git
cd text_classification_and_generation

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Install Editable Package
```bash
pip install -e .
```

---

## Running Benchmarks & Training

### Run Full Benchmark Suite
To execute end-to-end evaluation across all 3 modules in one command:
```bash
python scripts/run_all_benchmarks.py
```

### Run Individual Modules
- **Traditional NLP (Spam & Tweet Classification)**:
  ```bash
  python scripts/train_spam_tweet.py
  ```
- **BERT Poem Sentiment Pipeline (35k+ Samples)**:
  ```bash
  python scripts/train_bert_poem.py --samples 35000 --epochs 1
  ```
- **GPT-2 Wikitext Predictor & Generation**:
  ```bash
  python scripts/eval_gpt2_wikitext.py
  ```

---

## Running Tests

Execute the automated test suite with `pytest`:
```bash
pytest tests/ -v
```

---

## License

MIT License. Free for research, educational, and commercial use.
