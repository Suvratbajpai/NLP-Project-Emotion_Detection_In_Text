# save_pipeline.py
import os, re, joblib, pandas as pd, nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

nltk.download('stopwords')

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

# CHANGE this path if needed (relative or absolute)
train_path = 'train.txt'
train_df = pd.read_csv(train_path, sep=';', header=None, names=['Text','Emotion'])
# remove small classes if you did that earlier
train_df = train_df[~train_df['Emotion'].isin(['love','surprise'])].reset_index(drop=True)

# preprocess + vectorize
text_processor = TextProcessor(lower=True, stem=False)
X_proc = text_processor.fit_transform(train_df['Text'])
vectorizer = CountVectorizer(max_features=3000)
X_vec = vectorizer.fit_transform(X_proc)
y = train_df['Emotion']

# train base models
rf = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1)
svm = SVC(kernel='linear', gamma=1, C=0.5, probability=False, random_state=42)
logr = LogisticRegression(random_state=42, max_iter=1000)

rf.fit(X_vec, y)
svm.fit(X_vec, y)
logr.fit(X_vec, y)

# train VotingClassifier on vectorized data
voting = VotingClassifier(
    estimators=[('rf', RandomForestClassifier(n_estimators=50, random_state=42)),
                ('logr', LogisticRegression(random_state=42, max_iter=1000)),
                ('svm', SVC(kernel='linear', gamma=1, C=0.5, probability=False, random_state=42))],
    voting='hard'
)
voting.fit(X_vec, y)

# final pipeline: text processing -> vectorizer -> voting
final_pipeline = Pipeline([
    ('text_processing', text_processor),
    ('vectorizer', vectorizer),
    ('voting', voting)
])

os.makedirs('model', exist_ok=True)
joblib.dump(final_pipeline, 'model/pipeline.joblib')
print("Saved pipeline to model/pipeline.joblib")