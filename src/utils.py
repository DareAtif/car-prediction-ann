import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import pickle
import json

def plot_predictions(y_true, y_pred, title="Actual vs Predicted"):
    """
    Plot actual vs predicted values
    """
    plt.figure(figsize=(10, 6))
    
    # Scatter plot
    plt.scatter(y_true, y_pred, alpha=0.5, color='blue')
    
    # Perfect prediction line
    min_val = min(min(y_true), min(y_pred))
    max_val = max(max(y_true), max(y_pred))
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect Prediction')
    
    plt.xlabel('Actual Prices')
    plt.ylabel('Predicted Prices')
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()

def plot_residuals(y_true, y_pred):
    """
    Plot residuals to check model assumptions
    """
    residuals = y_true - y_pred.flatten()
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    # Residuals vs Predicted
    axes[0].scatter(y_pred, residuals, alpha=0.5)
    axes[0].axhline(y=0, color='r', linestyle='--')
    axes[0].set_xlabel('Predicted Values')
    axes[0].set_ylabel('Residuals')
    axes[0].set_title('Residuals vs Predicted')
    axes[0].grid(True, alpha=0.3)
    
    # Distribution of residuals
    axes[1].hist(residuals, bins=30, edgecolor='black', alpha=0.7)
    axes[1].set_xlabel('Residuals')
    axes[1].set_ylabel('Frequency')
    axes[1].set_title('Distribution of Residuals')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

def save_results(results, filename='../models/results.json'):
    """
    Save evaluation results to JSON
    """
    # Convert numpy types to Python types
    serializable_results = {}
    for key, value in results.items():
        if isinstance(value, np.ndarray):
            serializable_results[key] = value.tolist()
        elif isinstance(value, np.floating):
            serializable_results[key] = float(value)
        elif isinstance(value, np.integer):
            serializable_results[key] = int(value)
        else:
            serializable_results[key] = value
    
    with open(filename, 'w') as f:
        json.dump(serializable_results, f, indent=4)
    
    print(f"✅ Results saved to {filename}")

def load_results(filename='../models/results.json'):
    """
    Load evaluation results from JSON
    """
    with open(filename, 'r') as f:
        results = json.load(f)
    
    print(f"✅ Results loaded from {filename}")
    return results

def save_scaler(scaler, filename='../models/scaler.pkl'):
    """
    Save the scaler for future use
    """
    with open(filename, 'wb') as f:
        pickle.dump(scaler, f)
    
    print(f"✅ Scaler saved to {filename}")

def load_scaler(filename='../models/scaler.pkl'):
    """
    Load the scaler
    """
    with open(filename, 'rb') as f:
        scaler = pickle.load(f)
    
    print(f"✅ Scaler loaded from {filename}")
    return scaler

def create_sample_input():
    """
    Create a sample input for testing
    """
    sample = {
        'Age': 30,
        'KM': 50000,
        'Weight': 1165,
        'HP': 90,
        'MetColor': 1,
        'CC': 2000,
        'Doors': 3
    }
    return sample

def prepare_sample_for_prediction(sample, feature_names, scaler=None):
    """
    Prepare a single sample for prediction
    """
    df_sample = pd.DataFrame([sample])
    
    # Ensure correct column order
    df_sample = df_sample[feature_names]
    
    # Scale if scaler provided
    if scaler:
        df_sample[['Age', 'KM', 'Weight', 'HP', 'CC']] = scaler.transform(
            df_sample[['Age', 'KM', 'Weight', 'HP', 'CC']]
        )
    
    return df_sample

def explain_model():
    """
    Provide explanation of the model for interviews
    """
    explanation = """
    ===================================================
    CAR PRICE PREDICTION MODEL - INTERVIEW EXPLANATION
    ===================================================
    
    🎯 PROBLEM STATEMENT:
    Predict the price of used cars based on various features
    like age, kilometers driven, weight, horsepower, etc.
    
    📊 DATASET:
    - 1435 car records
    - 7 input features + 1 target (Price)
    - Features: Age, KM, Weight, HP, MetColor, CC, Doors
    
    🔧 DATA PREPROCESSING:
    1. Checked for missing values (none found)
    2. Handled outliers using IQR method
    3. Applied MinMaxScaler to normalize features
    4. Split data: 75% train, 25% test
    
    🧠 MODEL ARCHITECTURE:
    Input Layer (7 neurons) → BatchNormalization
    ↓
    Hidden Layer 1 (16 neurons, ReLU) → BatchNormalization → Dropout(0.2)
    ↓
    Hidden Layer 2 (32 neurons, ReLU) → BatchNormalization → Dropout(0.2)
    ↓
    Hidden Layer 3 (64 neurons, ReLU) → BatchNormalization
    ↓
    Hidden Layer 4 (32 neurons, ReLU)
    ↓
    Output Layer (1 neuron, linear)
    
    ⚙️ HYPERPARAMETERS:
    - Optimizer: Adam (learning rate = 0.001)
    - Loss Function: Mean Squared Error (MSE)
    - Batch Size: 20
    - Epochs: 100 (with early stopping)
    - Activation: ReLU for hidden layers
    - Kernel Initializer: He Uniform
    
    🏆 RESULTS:
    - R² Score: ~0.94 (94% variance explained)
    - MAE: ~800 (average error in price)
    - RMSE: ~1200
    
    🔍 KEY INSIGHTS:
    - Age and KM have highest negative correlation with price
    - Weight and HP have positive correlation
    - Model captures non-linear relationships well
    
    💡 WHY NEURAL NETWORKS?
    - Can capture complex non-linear patterns
    - Handles multiple features effectively
    - Scalable and can be improved with more data
    """
    
    print(explanation)
    return explanation