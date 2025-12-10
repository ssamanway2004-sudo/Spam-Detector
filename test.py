from flask import Flask, render_template, request

import joblib
import re
from nltk.corpus import stopwords
import nltk

# Download stopwords
nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

app = Flask(__name__)

# Load models and vectorizer
nb_model = joblib.load('models/naive_bayes_model.pkl')
lr_model = joblib.load('models/logistic_regression_model.pkl')
rf_model = joblib.load('models/random_forest_model.pkl')
vectorizer = joblib.load('models/tfidf_vectorizer.pkl')

# Function to clean text
def clean_text(text):
    text = re.sub(r'\W', ' ', text)
    text = text.lower()
    text = text.split()
    text = [word for word in text if word not in stop_words]
    return ' '.join(text)
"""
@app.route('/predict', methods=['POST'])
def predict():
    message = request.form['message']
    cleaned_message = clean_text(message)
    data = vectorizer.transform([cleaned_message])
    
    # Predict using Naive Bayes model
    prediction_nb = nb_model.predict(data)
    result_nb = 'Spam' if prediction_nb[0] == 1 else 'Not Spam'

    # Predict using Logistic Regression model
    prediction_lr = lr_model.predict(data)
    result_lr = 'Spam' if prediction_lr[0] == 1 else 'Not Spam'

    # Predict using Random Forest model
    prediction_rf = rf_model.predict(data)
    result_rf = 'Spam' if prediction_rf[0] == 1 else 'Not Spam'

    # You can choose to display results from any or all models
    result = {
        'Naive Bayes': result_nb,
        'Logistic Regression': result_lr,
        'Random Forest': result_rf
    }

    return render_template('result.html', result=result)
"""
# app.py (or test.py)
from flask import Flask, render_template, request, jsonify
# ... your imports and model loading ...

@app.route('/predict', methods=['POST'])
def predict():
    message = request.form.get('message', '')
    cleaned_message = clean_text(message)
    data = vectorizer.transform([cleaned_message])

    prediction_nb = nb_model.predict(data)
    result_nb = 'Spam' if prediction_nb[0] == 1 else 'Not Spam'

    prediction_lr = lr_model.predict(data)
    result_lr = 'Spam' if prediction_lr[0] == 1 else 'Not Spam'

    prediction_rf = rf_model.predict(data)
    result_rf = 'Spam' if prediction_rf[0] == 1 else 'Not Spam'

    results = {
        'Naive Bayes': result_nb,
        'Logistic Regression': result_lr,
        'Random Forest': result_rf
    }

    # compute majority overall
    spam_votes = sum(1 for v in results.values() if v.lower().startswith('spam'))
    safe_votes = len(results) - spam_votes
    overall = 'Spam' if spam_votes > safe_votes else 'Not Spam'

    # If client asked for JSON, reply JSON (AJAX friendly)
    if 'application/json' in request.headers.get('Accept', ''):
        return jsonify({"overall": overall, "models": results, "message": message})

    # Otherwise render the server-side result page
    return render_template('result.html', result=results, message=message)
