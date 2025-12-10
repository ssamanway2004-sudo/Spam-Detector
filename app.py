from flask import Flask, render_template, request, flash, redirect, url_for
from datetime import datetime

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

app = Flask(__name__)
# A secret key is required for flashing messages
app.config['SECRET_KEY'] = 'your_super_secret_key_change_this'

# This makes 'current_year' available in all templates
@app.context_processor
def inject_current_year():
    return {'current_year': datetime.now().year}

@app.route('/')
def home():
    return render_template('home.html')

@app.route('/index')
def index():
    return render_template('index.html')

# @app.route('/result', methods=['POST'])
# def result():
#     if request.method == 'POST':
#         text = request.form.get('message', '').strip()
        
#         # Simple keyword-based prediction logic
#         spam_keywords = [
#             "buy now", "free", "limited offer", "click here", "subscribe",
#             "win", "congratulations", "discount", "urgent", "money back",
#             "cash", "prize", "winner"
#         ]
        
#         message_lower = text.lower()
#         is_spam = any(keyword in message_lower for keyword in spam_keywords)
#         prediction = "Spam" if is_spam else "Not Spam"

#         return render_template(
#             'result.html',
#             message=text,
#             prediction=prediction
#         )
#     # Redirect to home if accessed via GET
#     return redirect(url_for('index'))

# New "About Us" page route
@app.route('/about')
def about():
    return render_template('about.html')

# New "Contact Us" page route
@app.route('/contact', methods=['GET', 'POST'])
def contact():
    if request.method == 'POST':
        # In a real app, you'd email this data
        name = request.form.get('name')
        email = request.form.get('email')
        message = request.form.get('message')
        
        # For this example, we'll just flash a success message
        flash(f'Thanks, {name}! Your message has been received.', 'success')
        return redirect(url_for('contact'))
        
    return render_template('contact.html')


from flask import request, render_template, jsonify
@app.route('/predict', methods=['POST'])
def predict():
    message = request.form.get('message', '')
    cleaned_message = clean_text(message)
    data = vectorizer.transform([cleaned_message])

    # model predictions (unchanged)
    prediction_nb = nb_model.predict(data)
    result_nb = 'Spam' if prediction_nb[0] == 1 else 'Not Spam'

    prediction_lr = lr_model.predict(data)
    result_lr = 'Spam' if prediction_lr[0] == 1 else 'Not Spam'

    prediction_rf = rf_model.predict(data)
    result_rf = 'Spam' if prediction_rf[0] == 1 else 'Not Spam'

    # collect model outputs
    result = {
        'Naive Bayes': result_nb,
        'Logistic Regression': result_lr,
        'Random Forest': result_rf
    }

    # Robust majority vote on the server (count exact / prefixed "spam")
    spam_votes = 0
    for v in result.values():
        vnorm = str(v).strip().lower()
        if vnorm == 'spam' or vnorm.startswith('spam'):
            spam_votes += 1

    total_votes = len(result)
    safe_votes = total_votes - spam_votes
    overall = 'Spam' if spam_votes > safe_votes else 'Not Spam'

    # debug log (temporary; you can remove later)
    print("DEBUG results:", result, "spam_votes:", spam_votes, "overall:", overall)

    # pass overall to template
    return render_template('result.html', result=result, message=message, overall=overall)


if __name__ == '__main__':
    app.run(debug=True)
