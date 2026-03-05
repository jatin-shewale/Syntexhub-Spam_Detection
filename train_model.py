import pandas as pd
import re
import joblib
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression


def clean_text(text):
    text = text.lower()
    text = re.sub(r'\[.*?\]', '', text)
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'<.*?>+', '', text)
    text = re.sub(r'[%s]' % re.escape("!\"#$%&'()*+,-./:;<=>?@[\]^_`{|}~"), '', text)
    text = re.sub(r'\n', ' ', text)
    text = re.sub(r'\w*\d\w*', '', text)
    return text


def train_and_save():
    df = pd.read_csv('spamhamdata.csv', sep='\t', encoding='latin-1')
    df = df.iloc[:, :2]
    df.columns = ['label', 'message']
    df['message'] = df['message'].apply(clean_text)
    df['label'] = df['label'].map({'ham': 0, 'spam': 1})

    X = df['message']
    y = df['label']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = Pipeline([
        ('tfid', CountVectorizer(stop_words='english')),
        ('model', LogisticRegression(max_iter=1000))
    ])
    pipeline.fit(X_train, y_train)

    joblib.dump(pipeline, 'Spam_Detection.pkl')
    print('Model trained and saved to Spam_Detection.pkl')


if __name__ == '__main__':
    train_and_save()
