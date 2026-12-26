"""Project 5: Deployed web app — the spam AI from Project 4, live on the internet."""
import joblib
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

app = FastAPI(title="Spam Checker")
model = joblib.load("spam_model.joblib")
SPAM = list(model.classes_).index("spam")

class Message(BaseModel):
    text: str

@app.post("/predict")
def predict(msg: Message):
    p = float(model.predict_proba([msg.text])[0][SPAM])
    return {"spam_probability": round(p, 3), "is_spam": p >= 0.5}

PAGE = """<!doctype html><html><head><meta name=viewport content="width=device-width">
<title>Spam Checker</title><style>body{font-family:sans-serif;max-width:560px;margin:40px auto;padding:0 16px}
textarea{width:100%;height:90px;font-size:16px}button{font-size:18px;padding:8px 18px;margin-top:8px}
#out{font-size:22px;margin-top:16px;font-weight:bold}</style></head><body>
<h1>Is this message spam?</h1><textarea id=t placeholder="Paste a text message"></textarea><br>
<button onclick="go()">Check</button><div id=out></div>
<script>async function go(){const r=await fetch('/predict',{method:'POST',headers:{'Content-Type':'application/json'},
body:JSON.stringify({text:document.getElementById('t').value})});const d=await r.json();
document.getElementById('out').textContent=(d.is_spam?'SPAM ':'Not spam ')+Math.round(d.spam_probability*100)+'%';}</script>
</body></html>"""

@app.get("/", response_class=HTMLResponse)
def home():
    return PAGE
