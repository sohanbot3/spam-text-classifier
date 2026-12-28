# Spam Text Classifier

NLP project using TF-IDF + Multinomial Naive Bayes to classify messages as ham or spam.

## How to Run (Terminal)

pip install -r requirements.txt
python train.py
python predict.py

## Run as a Web App (Streamlit)

After training (so `models/` exists):

streamlit run app.py

Then open the URL shown in your terminal (usually http://localhost:8501).