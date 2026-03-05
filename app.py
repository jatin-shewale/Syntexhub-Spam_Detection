from flask import Flask, render_template, request
import joblib
import re

app = Flask(__name__)

# load model
pipeline = joblib.load('Spam_Detection.pkl')


def clean_text(text):
    text = text.lower()
    text = re.sub(r'\[.*?\]', '', text)
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'<.*?>+', '', text)
    text = re.sub(r'[%s]' % re.escape("!\"#$%&'()*+,-./:;<=>?@[\]^_`{|}~"), '', text)
    text = re.sub(r'\n', ' ', text)
    text = re.sub(r'\w*\d\w*', '', text)
    return text

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    message = request.form.get('message', '')
    if not message:
        return render_template('index.html', error='Please enter a message')
    clean = clean_text(message)
    pred = pipeline.predict([clean])[0]
    result = 'Spam' if pred == 1 else 'Ham'
    prob = pipeline.predict_proba([clean])[0][pred]
    return render_template('index.html', message=message, result=result, probability=prob)

if __name__ == '__main__':
    app.run(debug=True, port=5003)
