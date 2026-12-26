"""Project 4: AI/ML mini project — SMS spam classifier (UCI SMS Spam Collection)."""
import pandas as pd, joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score

df = pd.read_csv("SMSSpamCollection", sep="\t", names=["label", "text"])
X_train, X_test, y_train, y_test = train_test_split(
    df.text, df.label, test_size=0.2, random_state=42, stratify=df.label)

model = make_pipeline(TfidfVectorizer(lowercase=True, stop_words="english"), MultinomialNB(alpha=0.1))
model.fit(X_train, y_train)

pred = model.predict(X_test)
print(f"Messages: {len(df)}  (train {len(X_train)}, test {len(X_test)})")
print(f"Accuracy:  {accuracy_score(y_test, pred):.1%}")
print(f"Precision: {precision_score(y_test, pred, pos_label='spam'):.1%}")
print(f"Recall:    {recall_score(y_test, pred, pos_label='spam'):.1%}")

for msg in ["Congratulations! You WON a free iPhone. Click here to claim now",
            "Hey, are we still meeting for lunch tomorrow?",
            "URGENT: your account is locked, reply with your PIN to unlock"]:
    p = model.predict_proba([msg])[0][list(model.classes_).index("spam")]
    print(f"{p:6.1%} spam  <- {msg}")

joblib.dump(model, "spam_model.joblib")
print("Saved spam_model.joblib")
