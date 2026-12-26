# Spam Checker: Python + FastAPI + scikit-learn

Paste a text message and an AI model tells you how likely it is to be spam.

**Live demo:** https://spam-checker-jxds.onrender.com
> Hosted on Render's free plan: the first visit after a quiet period can take 30–60 seconds while the app wakes up.

## How it works
- **Model:** TF-IDF + Multinomial Naive Bayes (scikit-learn), trained on the
  [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) (5,572 real text messages).
- **Results on 1,115 held-out test messages:** accuracy 98.4%, spam precision 97.8%, spam recall 89.9%.
  (A model that always says "not spam" would already get 86.6% accuracy, which is why precision and recall matter.)
- **App:** FastAPI serves one page and a JSON endpoint.

## API
```
POST /predict
{"text": "FREE entry to win a prize, text WIN now"}
-> {"spam_probability": 0.996, "is_spam": true}
```

## Run it locally
```
pip install -r requirements.txt
uvicorn app:app --reload
```
Then open http://127.0.0.1:8000

## Retrain the model
Download the dataset, put `SMSSpamCollection` next to `train_model.py`, then run `python train_model.py`.

## What I learned
Turning a trained model into a small web app and deploying it, and why accuracy alone can be misleading on unbalanced data.

---
Built for the Your Code Mentor video "5 Python Projects That Actually Get You Hired".
