# Custom Sentiment Analysis — Train, Evaluate and Compare

> Dataset: NLTK Movie Reviews Corpus (2000 labelled reviews)  
> Task: Binary sentiment classification (Positive / Negative)  
> Models: NLTK Naive Bayes · BiLSTM + BPE · TextBlob

---

## Project Overview

This project trains and evaluates three sentiment analysis models on the NLTK Movie Reviews dataset. The reference baseline (NLTK Naive Bayes) is reproduced and then benchmarked against two custom models: a Bidirectional LSTM with Byte Pair Encoding tokenization, and a TextBlob lexicon-based classifier.

All three models are evaluated on the **same held-out test set of 400 reviews** for a fair comparison.

---

## Dataset

| Property | Value |
|---|---|
| Source | `nltk.corpus.movie_reviews` |
| Total reviews | 2,000 |
| Positive reviews | 1,000 |
| Negative reviews | 1,000 |
| Train / Test split | 80% / 20% (stratified) |
| Training samples | 1,600 |
| Test samples | 400 |

---

## Final Model Comparison

| Model | Type | Accuracy | Precision | Recall | F1 Score |
|---|---|---|---|---|---|
| **NLTK Naive Bayes** | Probabilistic | **76.75%** | **0.8057** | 0.7050 | **0.7520** |
| TextBlob (Lexicon-Based) | Rule-Based | 75.00% | 0.7500 | **0.7500** | 0.7500 |
| BiLSTM + BPE Tokenization | Neural Network | 62.00% | 0.6212 | 0.6150 | 0.6181 |

**Winner: NLTK Naive Bayes** — highest accuracy and F1 on this small corpus.

---

## Models

### Baseline — NLTK Naive Bayes
- Bag-of-words approach using top 2,000 most frequent non-stopword words
- Vocabulary built from training set only (no leakage)
- Strong performer because sentiment correlates with individual high-signal words ("awful", "waste", "beautifully")

### Model 1 — Bidirectional LSTM with BPE Tokenization
- **BPE sub-word tokenizer** trained on training set only (vocab size: 10,000)
- Architecture: `Embedding → BiLSTM(64) → Dropout → BiLSTM(32) → Dropout → Dense(64) → Sigmoid`
- Total parameters: 751,489
- Early stopping with patience=5 restored best weights from epoch 3
- **Limitation:** 1,440 training samples is too small — model overfit by epoch 5

### Model 2 — TextBlob Lexicon-Based
- Pre-built fixed polarity lexicon, no training required
- Threshold calibrated from training set (0.0921) — improved accuracy from 58% → 75%
- **Limitation:** Cannot handle irony, sarcasm, or negation

---

## Why the BiLSTM Underperformed

The BiLSTM scored lowest (62%) despite being the most sophisticated model. With only 1,440 training samples, it overfits rapidly — training accuracy reached 99% by epoch 5 while validation accuracy plateaued at 63%. On a larger corpus like the Stanford Large Movie Review Dataset (25,000 samples), the BiLSTM would be expected to significantly outperform Naive Bayes.

---

## Repository Structure

```
├── Task2_Sentiment_Analysis_V2.ipynb     # Main notebook
├── Task2_Sentiment_Analysis_V2.pdf       # Exported notebook with outputs
└── README.md
```

---

## Tech Stack

| Tool | Purpose |
|---|---|
| Python | Core language |
| NLTK | Dataset + Naive Bayes baseline |
| TensorFlow / Keras | BiLSTM neural network |
| Hugging Face `tokenizers` | BPE sub-word tokenization |
| TextBlob | Lexicon-based classifier |
| Scikit-learn | Metrics, train/test split |
| Matplotlib / Seaborn | Confusion matrices, comparison charts |

---

## How to Run

### 1. Install dependencies
```bash
pip install nltk tensorflow textblob tokenizers scikit-learn matplotlib seaborn
```

### 2. Run the notebook
```bash
jupyter notebook Task2_Sentiment_Analysis_V2.ipynb
```

The first cell installs all required packages automatically.

---

## Key Takeaways

| Model | Strength | Limitation |
|---|---|---|
| NLTK Naive Bayes | Fast, interpretable, strong on small data | Ignores word order and context |
| BiLSTM + BPE | Captures sequence, context, sub-word meaning | Requires large data to generalise |
| TextBlob | Zero training, instant deployment, calibratable | Domain-general lexicon, struggles with irony |
