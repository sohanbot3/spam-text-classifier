import joblib

model = joblib.load("models/spam_model.pkl")
vectorizer = joblib.load("models/tfidf_vectorizer.pkl")

samples = [
    "Hey, are you free tonight?",
    "WIN a free iPhone now click this link",
    "Let's study together tomorrow",
    "Claim your free prize today"
]

for msg in samples:
    vec = vectorizer.transform([msg])
    pred = model.predict(vec)[0]
    print(f"{pred.upper():4} -> {msg}")