from setuptools import setup, find_packages

setup(
    name="text_classification_and_generation",
    version="1.0.0",
    description="NLP project implementing Traditional NLP (TF-IDF/Word2Vec), BERT Poem Sentiment Analysis, and GPT-2 Wikitext Predictor.",
    author="Penguinn",
    packages=find_packages(),
    python_requires=">=3.8",
    install_requires=[
        "torch",
        "transformers",
        "scikit-learn",
        "datasets",
        "nltk",
        "pandas",
        "numpy",
        "tqdm"
    ],
)
