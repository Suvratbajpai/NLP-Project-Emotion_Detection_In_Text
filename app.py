# app.py
import streamlit as st
import joblib
import os
import re
import nltk
import numpy as np
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.base import BaseEstimator, TransformerMixin

st.set_page_config(page_title="Emotion Detector", layout="centered")

# --- Ensure NLTK stopwords available ---
try:
    _ = stopwords.words('english')
except LookupError:
    with st.spinner("Downloading NLTK stopwords..."):
        nltk.download('stopwords')

# --- TextProcessor class (must match the one used when saving pipeline) ---
class TextProcessor(BaseEstimator, TransformerMixin):
    def __init__(self, lower=True, stem=False):
        self.lower = lower
        self.stem = stem

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        def text_processing(text):
            processed_text = re.sub('[^a-zA-Z]', ' ', str(text))
            if self.lower:
                processed_text = processed_text.lower()
            tokens = processed_text.split()
            if self.stem:
                ps = PorterStemmer()
                tokens = [ps.stem(w) for w in tokens if w not in set(stopwords.words('english'))]
            return ' '.join(tokens)
        return [text_processing(text) for text in X]

# --- Utility functions ---
def softmax(x):
    ex = np.exp(x - np.max(x))
    return ex / ex.sum(axis=1, keepdims=True)

EMOJI = {
    "joy": "😊",
    "sadness": "😢",
    "anger": "😡",
    "fear": "😨"
}

COLORS = {  # Background color for each emotion (hex)
    "joy": "#F9E79F",      # soft yellow
    "sadness": "#AED6F1",  # light blue
    "anger": "#F5B7B1",    # light red/pink
    "fear": "#D7BDE2"      # light purple
}

# --- Load pipeline (must come after TextProcessor class definition) ---
@st.cache_resource(show_spinner=False)
def load_pipeline():
    model_path = os.path.join("model", "pipeline.joblib")
    if not os.path.exists(model_path):
        st.error("Model file not found at model/pipeline.joblib. Run save_pipeline.py first.")
        st.stop()
    return joblib.load(model_path)

pipeline = load_pipeline()

# Extract preprocessing and vectorizer from pipeline if available
text_processor = pipeline.named_steps.get('text_processing', None)
vectorizer = pipeline.named_steps.get('vectorizer', None)
voting_clf = pipeline.named_steps.get('voting', None)  # this is VotingClassifier inside pipeline

# Try to obtain individual estimators from the voting classifier (if present)
estimators_dict = {}
if voting_clf is not None and hasattr(voting_clf, 'named_estimators_'):
    # named_estimators_ maps names to fitted estimators
    # Typical keys: 'rf', 'logr', 'svm'
    for name, est in voting_clf.named_estimators_.items():
        estimators_dict[name] = est

# Map selectable model labels to how we'll call them
MODEL_CHOICES = {
    "Voting (ensemble)": "voting",
    "Random Forest": "rf",
    "SVM": "svm",
    "Logistic Regression": "logr"
}

st.title("Emotion Detection")
st.write("Predict emotion from text (joy, sadness, anger, fear).")

# --- Sidebar for model choice and settings ---
st.sidebar.header("Model & Settings")
model_choice_label = st.sidebar.selectbox("Choose model", list(MODEL_CHOICES.keys()), index=0)
model_choice = MODEL_CHOICES[model_choice_label]
show_probs = st.sidebar.checkbox("Show per-class probabilities", value=True)
max_display = st.sidebar.slider("Max rows to show (batch)", 1, 200, 50)

# --- Helper to get prediction + probabilities for a single text ---
def predict_with_model(texts, model_key):
    """
    texts: list of raw strings
    model_key: 'voting'|'rf'|'svm'|'logr'
    returns: preds (list), probs (ndarray NxC or None), classes (list)
    """
    # Preprocess & vectorize
    X_proc = text_processor.transform(texts) if text_processor is not None else texts
    X_vec = vectorizer.transform(X_proc) if vectorizer is not None else texts

    if model_key == 'voting':
        # pipeline.predict handles preprocessing internally
        preds = pipeline.predict(texts)
        probs = None
        # Try to get predict_proba from pipeline (voting may not support it if underlying models lack proba)
        try:
            probs = pipeline.predict_proba(texts)
        except Exception:
            probs = None
        classes = pipeline.classes_.tolist() if hasattr(pipeline, 'classes_') else None
        return preds, probs, classes

    # For individual estimators, use vectorized X_vec and estimator from voting_clf
    if model_key in estimators_dict:
        clf = estimators_dict[model_key]
        # predict
        preds = clf.predict(X_vec)
        probs = None
        classes = None
        # try predict_proba
        if hasattr(clf, "predict_proba"):
            probs = clf.predict_proba(X_vec)
            classes = clf.classes_.tolist()
        else:
            # If no predict_proba, try decision_function -> softmax to get pseudo-probs
            if hasattr(clf, "decision_function"):
                df = clf.decision_function(X_vec)
                # sklearn returns shape (n_samples,) for binary, (n_samples,n_classes) for multiclass
                if df.ndim == 1:
                    # binary case: stack [-df, df] to make 2-class scores
                    df = np.vstack([-df, df]).T
                probs = softmax(df)
                # try to get classes from vectorizer/label encoder: use voting_clf.classes_ if present
                classes = voting_clf.classes_.tolist() if voting_clf is not None and hasattr(voting_clf, 'classes_') else None
            else:
                probs = None
        return preds, probs, classes

    # fallback: use pipeline
    preds = pipeline.predict(texts)
    probs = None
    try:
        probs = pipeline.predict_proba(texts)
    except Exception:
        probs = None
    classes = pipeline.classes_.tolist() if hasattr(pipeline, 'classes_') else None
    return preds, probs, classes

# --- UI: single prediction ---
st.header("Single prediction")
text = st.text_area("Enter text", height=120)
if st.button("Predict"):
    if not text.strip():
        st.warning("Please enter text.")
    else:
        with st.spinner("Predicting..."):
            preds, probs, classes = predict_with_model([text], model_choice)
            pred = preds[0]
            # pick confidence if available
            conf_val = None
            if probs is not None:
                classes_list = classes if classes is not None else (pipeline.classes_.tolist() if hasattr(pipeline, 'classes_') else None)
                # find index of predicted class
                if classes_list is not None:
                    try:
                        idx = classes_list.index(pred)
                        conf_val = float(probs[0][idx])
                    except Exception:
                        # fallback to max prob
                        conf_val = float(np.max(probs[0]))
                else:
                    conf_val = float(np.max(probs[0]))
            # Display colored box with emoji + label
            emoji = EMOJI.get(pred, "")
            color = COLORS.get(pred, "#EEEEEE")
            conf_text = f" — Confidence: {conf_val:.2f}" if conf_val is not None and show_probs else ""
            html = f"""
            <div style="background:{color};padding:18px;border-radius:10px">
                <h2 style="margin:0;padding:0">{emoji}  <span style="vertical-align:middle">{pred.upper()}{conf_text}</span></h2>
            </div>
            """
            st.markdown(html, unsafe_allow_html=True)
            # Show full per-class probabilities table if available
            if probs is not None and show_probs:
                classes_display = classes if classes is not None else (pipeline.classes_.tolist() if hasattr(pipeline, 'classes_') else None)
                if classes_display is not None:
                    prob_df = pd.DataFrame(probs[0].reshape(1, -1), columns=classes_display)
                    st.write("Per-class probabilities:")
                    st.table(prob_df.T.rename(columns={0: "probability"}))
                else:
                    st.write("Probabilities available but class labels not found.")

st.markdown("---")

# --- UI: batch predictions ---
st.header("Batch predictions (CSV with 'Text' column)")
uploaded = st.file_uploader("Upload CSV", type=["csv"])
if uploaded is not None:
    try:
        df = pd.read_csv(uploaded)
    except Exception as e:
        st.error(f"Could not read CSV file: {e}")
        st.stop()

    if 'Text' not in df.columns:
        st.error("CSV must contain a column named 'Text'.")
    else:
        with st.spinner("Running batch predictions..."):
            texts = df['Text'].astype(str).tolist()
            preds, probs, classes = predict_with_model(texts, model_choice)
            df['prediction'] = preds
            # Add confidence column if probabilities available
            if probs is not None:
                max_probs = np.max(probs, axis=1)
                df['confidence'] = max_probs.round(3)
            else:
                df['confidence'] = None
        st.dataframe(df.head(max_display))
        csv = df.to_csv(index=False).encode('utf-8')
        st.download_button("Download predictions", csv, "predictions.csv", "text/csv")

# st.markdown("---")
# st.write("Notes:")
# st.markdown("- If SVM was trained without `probability=True` it will not provide `predict_proba`. The app computes pseudo-probabilities from `decision_function` when possible.")
# st.markdown("- To get true probabilities for SVM, retrain SVM with `SVC(..., probability=True)` (this increases training time).")