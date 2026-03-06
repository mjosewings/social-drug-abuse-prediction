# Drug Abuse Prediction from Social Media Data

An AI-powered tool to predict drug abuse behaviors and substance-use trends by analyzing social media text. It uses **NLP** (tokenization, TF-IDF, sentiment) and **machine learning** (Random Forest, SVM, Neural Networks) to classify content and users into risk categories (e.g., at-risk vs non-risk) and to support early intervention and public health insights.

## Features

- **Data collection**: Reddit (PRAW) and Twitter (Tweepy) APIs with configurable keywords and subreddits
- **Preprocessing**: Tokenization, stemming, stop-word removal, URL/number stripping; Bag-of-Words and TF-IDF
- **Sentiment & emotion**: VADER sentiment analysis (compound, neg, pos, neu) to capture distress indicators
- **Pattern recognition**: Random Forest, SVM, and MLP classifiers for at-risk vs non-risk
- **Data integration**: Text + metadata (author, platform, date) and optional sentiment features
- **Visualization**: Streamlit dashboard with single-text and batch prediction, risk distribution and trend charts
- **Deployment-ready**: Flask-compatible structure; models saved with joblib for reuse

## Project structure

```
.
├── config/                 # Settings and keywords
│   ├── settings.py
│   └── keywords.py
├── src/
│   ├── data_collection/    # Reddit, Twitter collectors
│   ├── preprocessing/      # Text cleaning, TF-IDF, BoW
│   ├── sentiment/           # VADER sentiment
│   └── models/              # Train and predict (RF, SVM, MLP)
├── app/
│   └── streamlit_app.py    # Streamlit dashboard
├── scripts/
│   ├── generate_sample_data.py   # Demo labeled dataset
│   └── run_collect_and_train.py  # End-to-end collect + train
├── data/                   # raw/ and processed/
├── models/                 # Saved classifier, vectorizer, preprocessor
├── notebooks/              # Jupyter experiments
└── requirements.txt
```

## Setup

1. **Clone and create environment**

   ```bash
   cd social-drug-abuse-prediction
   python -m venv venv
   source venv/bin/activate   # Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. **API credentials (optional)**

   - Copy `.env.example` to `.env` and fill in:
     - **Reddit**: [Create an app](https://www.reddit.com/prefs/apps) and set `REDDIT_CLIENT_ID`, `REDDIT_CLIENT_SECRET`, `REDDIT_USER_AGENT`.
     - **Twitter**: Use [Developer Portal](https://developer.twitter.com/) and set `TWITTER_BEARER_TOKEN` (and optionally API key/secret for write access).
   - If you skip this, you can still use the **sample labeled data** and train the model.

3. **NLTK data (first run)**

   ```bash
   python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab'); nltk.download('stopwords')"
   ```

## Quick start

- **Train a model** (uses sample data if no Reddit credentials):

  ```bash
  python scripts/run_collect_and_train.py --model random_forest
  ```

  Options: `--model random_forest | svm | mlp`, `--no-reddit` to skip Reddit.

- **Run the dashboard**

  ```bash
  streamlit run app/streamlit_app.py
  ```

  Then use **Single text** to paste a post and get a risk prediction, or **Batch upload** to upload a CSV with a `text` column and download results.

## Data and labeling

- **Sample data**: `scripts/generate_sample_data.py` creates `data/processed/sample_labeled.csv` with synthetic labels (keyword-based) for demo.
- **Your own data**: Use Reddit/Twitter collectors to gather posts, then add a `label` column: `1` or `"at_risk"` for at-risk, `0` or `"non_risk"` for non-risk. Place CSVs in `data/raw/` or `data/processed/` and point the training script at them (extend `run_collect_and_train.py` or call `train_and_evaluate()` from a notebook).

## Technologies

- **Python**: Pandas, NumPy, scikit-learn, NLTK, VADER, (optional) PyTorch/Transformers
- **APIs**: PRAW (Reddit), Tweepy (Twitter)
- **Dashboard**: Streamlit, Plotly
- **Deployment**: Flask-ready; can add a REST API and deploy to Heroku or similar

## Applications

- Early intervention for individuals at risk of addiction  
- Supporting mental health professionals with population-level substance-use trends  
- Public health monitoring and insight from social media

## License

Use and adapt for research and non-commercial purposes; ensure compliance with platform ToS (Reddit, Twitter) and privacy/ethics guidelines when collecting and analyzing social media data.
