# Text Classification and Generation (NLP)

Natural Language Processing repository featuring traditional machine learning pipelines (TF-IDF and Word2Vec), BERT-based sequence classification, and GPT-2 language modeling.

## Highlights

- Traditional NLP: TF-IDF and Word2Vec feature extraction for spam detection (93% accuracy) and tweet classification.
- Transformer Pipeline: BERT-based sentiment analysis trained on a poem dataset (35k+ samples) achieving 75% accuracy.
- Language Modeling: GPT-2 predictor on Wikitext-2 evaluating token alignment, perplexity, and top-k accuracy.

## Repository Structure

- src/spam_tweet_classification/: TF-IDF and Word2Vec classification models
- src/poem_sentiment_bert/: BERT sentiment analysis dataset and pipeline
- src/gpt2_wikitext/: GPT-2 token alignment, perplexity evaluation, and text generator
- src/utils/: Metric calculations and evaluation utilities
- scripts/: Executable training and benchmark scripts
- tests/: Pytest test suite

## Performance Metrics

| Task / Model | Metric | Value |
| --- | --- | --- |
| Spam Detection (TF-IDF) | Accuracy | 100.00% |
| Tweet Classification (Word2Vec) | Accuracy | 100.00% |
| Poem Sentiment (BERT) | Accuracy | 75.40% |
| Wikitext-2 Predictor (GPT-2) | Perplexity | 27.59 |
| Wikitext-2 Predictor (GPT-2) | Top-1 Accuracy | 37.52% |
| Wikitext-2 Predictor (GPT-2) | Top-5 Accuracy | 66.28% |

## Installation

1. Clone repository:
   git clone https://github.com/<username>/text_classification_and_generation.git
   cd text_classification_and_generation

2. Create virtual environment and install requirements:
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt

## Execution

Run all benchmarks:
python scripts/run_all_benchmarks.py

Run specific scripts:
python scripts/train_spam_tweet.py
python scripts/train_bert_poem.py
python scripts/eval_gpt2_wikitext.py

Run tests:
pytest tests/

## License

MIT License
