from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import tensorflow as tf
import pickle
import sys
sys.path.append('./src')

from utils import load_scaler, prepare_sample_for_prediction

app = Flask(__name__)

# Load model and scaler
model = tf.keras.models.load_model('models/car_price_model.h5')
scaler = load_scaler('models/scaler.pkl')

# Feature names
feature_names = ['Age', 'KM', 'Weight', 'HP', 'MetColor', 'CC', 'Doors']

@app.route('/')
def home():
    """
    Home page
    """
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """
    Predict endpoint
    """
    try:
        # Get data from form
        data = {
            'Age': float(request.form['Age']),
            'KM': float(request.form['KM']),
            'Weight': float(request.form['Weight']),
            'HP': float(request.form['HP']),
            'MetColor': int(request.form['MetColor']),
            'CC': float(request.form['CC']),
            'Doors': int(request.form['Doors'])
        }
        
        # Prepare data for prediction
        input_df = prepare_sample_for_prediction(data, feature_names, scaler)
        
        # Make prediction
        prediction = model.predict(input_df)[0][0]
        
        return render_template('index.html', 
                             prediction_text=f'Predicted Car Price: ₹{prediction:,.2f}')
    
    except Exception as e:
        return render_template('index.html', 
                             prediction_text=f'Error: {str(e)}')

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """
    API endpoint for predictions
    """
    try:
        data = request.get_json()
        
        # Prepare data
        input_df = prepare_sample_for_prediction(data, feature_names, scaler)
        
        # Make prediction
        prediction = model.predict(input_df)[0][0]
        
        return jsonify({
            'success': True,
            'prediction': float(prediction),
            'message': 'Prediction successful'
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400

if __name__ == '__main__':
    app.run(debug=True, port=5000)