# Spam Detection Project

## Overview
This project implements a machine learning-based spam detection system that classifies SMS messages as either **spam** or **ham** (legitimate messages). The project uses natural language processing techniques and machine learning classifiers to automatically identify and filter out spam messages.

## Dataset
- **File**: `spamhamdata.csv`
- **Format**: Tab-separated values (TSV)
- **Encoding**: Latin-1
- **Structure**: Two columns - `label` (ham/spam) and `message` (message text)

## Project Structure
```
Task 2/
├── Spam Detection.ipynb          # Main notebook with the complete pipeline
├── spamhamdata.csv               # Dataset containing labeled messages
├── train_model.py                # script to retrain the model
├── Spam_Detection.pkl            # Trained model (saved)
├── app.py                        # Flask web frontend
├── templates/
│   └── index.html                # message input form
├── static/
│   ├── style.css
└── README.md                      # This file
```

## Pipeline Overview

### 1. **Data Loading & Preparation**
   - Load data from CSV with proper encoding
   - Select relevant columns (label and message)
   - Explore data distribution (spam vs ham ratio)

### 2. **Text Preprocessing**
   - Convert text to lowercase
   - Remove brackets and URLs
   - Remove HTML tags
   - Remove special characters and punctuation
   - Remove newlines
   - Remove digits

### 3. **Data Splitting**
   - Split data into training (80%) and testing (20%)
   - Use stratified sampling to maintain class balance

### 4. **Feature Extraction & Modeling**
   - **Vectorization**: TfidfVectorizer and CountVectorizer with English stop words
   - **Models Tested**:
     - Logistic Regression (with TfidfVectorizer)
     - Multinomial Naive Bayes (with CountVectorizer)

### 5. **Model Evaluation**
   - Accuracy Score
   - Confusion Matrix
   - Classification Report (Precision, Recall, F1-Score)

### 6. **Model Deployment**
   - Save trained model using joblib
   - Create prediction function for new messages

## Key Features

### Text Cleaning Function
```python
def clean_text(text):
    # Converts to lowercase
    # Removes URLs, HTML tags, special characters, digits
    # Removes extra whitespace
```

### Prediction Function
```python
def predict_spam_ham(message):
    # Cleans input message
    # Uses loaded model to predict
    # Returns "Spam" or "Ham"
```

## Results
The Multinomial Naive Bayes model was selected and trained on the dataset:
- **Accuracy**: High classification accuracy on test set
- **Performance**: Evaluated using multiple metrics (precision, recall, F1-score)
- **Model File**: `Spam_Detection.pkl` - Ready for production use

## Usage

### Running the Notebook
1. Open `Spam Detection.ipynb` in Jupyter Notebook
2. Run cells sequentially from top to bottom
3. The model will be trained and saved automatically

### Using the Trained Model
```python
import joblib

# Load the model
model = joblib.load("Spam_Detection.pkl")

# Make predictions
message = "Your message here"
result = predict_spam_ham(message)
print(f"Classification: {result}")
```

## Dependencies
- pandas
- numpy
- scikit-learn
- matplotlib
- joblib
- re (built-in)

## Installation
```bash
pip install pandas numpy scikit-learn matplotlib joblib
```

## Example Predictions

**Example 1 (Spam):**
- Input: "Congratulations! You've won a $1,000 Walmart gift card. Go to http://bit.ly/123456 to claim now."
- Output: Spam

**Example 2 (Ham):**
- Input: "Hey, Bro what's up?"
- Output: Ham

## Model Performance Metrics
- **Classification Report**: Includes precision, recall, and F1-score for both classes
- **Confusion Matrix**: Shows true positives, true negatives, false positives, and false negatives
- **Overall Accuracy**: Percentage of correctly classified messages

## Future Improvements

## Interactive Web Frontend

A simple Flask app provides a colourful form for classifying messages directly from the browser. Follow these steps:

**Run the web server**:
   ```powershell
   python app.py
   ```
   Server listens on `http://127.0.0.1:5003`.
   
**Open a browser**, paste a message, and hit **Classify**.

The interface uses a pastel gradient and clearly indicates spam vs ham with coloured panels. Adjust or deploy the app as needed.


## Future Improvements
- Experiment with additional models (SVM, Random Forest, Neural Networks)
- Implement hyperparameter tuning
- Use advanced NLP techniques (word embeddings, BERT)
- Add real-time API endpoint for spam detection
- Improve text preprocessing (lemmatization, stemming)
- Handle multi-language spam detection

## Author
Jatin Shewale

Syntexhub
