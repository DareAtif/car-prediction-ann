import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import numpy as np
import matplotlib.pyplot as plt

class CarPriceModel:
    def __init__(self, input_dim):
        """
        Initialize the neural network model
        """
        self.input_dim = input_dim
        self.model = None
        self.history = None
        
    def build_model(self, architecture='complex'):
        """
        Build the neural network architecture
        """
        self.model = Sequential()
        
        if architecture == 'simple':
            # Simple architecture
            self.model.add(Dense(16, activation='relu', input_dim=self.input_dim, 
                                 kernel_initializer='he_uniform'))
            self.model.add(Dense(8, activation='relu', kernel_initializer='he_uniform'))
            self.model.add(Dense(1, kernel_initializer='he_uniform'))
            
        elif architecture == 'complex':
            # Complex architecture (as in notebook but enhanced)
            self.model.add(Dense(16, activation='relu', input_dim=self.input_dim,
                                 kernel_initializer='he_uniform'))
            self.model.add(BatchNormalization())
            
            self.model.add(Dense(32, activation='relu', kernel_initializer='he_uniform'))
            self.model.add(BatchNormalization())
            self.model.add(Dropout(0.2))
            
            self.model.add(Dense(64, activation='relu', kernel_initializer='he_uniform'))
            self.model.add(BatchNormalization())
            self.model.add(Dropout(0.2))
            
            self.model.add(Dense(32, activation='relu', kernel_initializer='he_uniform'))
            self.model.add(Dense(1, kernel_initializer='he_uniform'))
        
        print(f"✅ Model built with {architecture} architecture")
        print(self.model.summary())
        return self.model
    
    def compile_model(self, learning_rate=0.001):
        """
        Compile the model with optimizer and loss function
        """
        optimizer = Adam(learning_rate=learning_rate)
        
        self.model.compile(
            optimizer=optimizer,
            loss='mean_squared_error',
            metrics=[tf.keras.metrics.R2Score(), 'mae']
        )
        
        print("✅ Model compiled successfully")
    
    def train(self, X_train, y_train, X_val=None, y_val=None, 
              epochs=100, batch_size=20, patience=10):
        """
        Train the model with callbacks
        """
        # Callbacks
        callbacks = [
            EarlyStopping(
                monitor='val_loss' if X_val is not None else 'loss',
                patience=patience,
                restore_best_weights=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss' if X_val is not None else 'loss',
                factor=0.5,
                patience=5,
                min_lr=0.00001,
                verbose=1
            ),
            ModelCheckpoint(
                '../models/best_model.h5',
                monitor='val_loss' if X_val is not None else 'loss',
                save_best_only=True,
                verbose=1
            )
        ]
        
        # Validation data
        validation_data = (X_val, y_val) if X_val is not None else None
        
        # Train the model
        self.history = self.model.fit(
            X_train, y_train,
            batch_size=batch_size,
            epochs=epochs,
            validation_data=validation_data,
            callbacks=callbacks,
            verbose=1
        )
        
        print("✅ Model training completed")
        return self.history
    
    def evaluate(self, X_test, y_test):
        """
        Evaluate the model on test data
        """
        loss, r2, mae = self.model.evaluate(X_test, y_test, verbose=0)
        
        # Make predictions
        y_pred = self.model.predict(X_test)
        
        # Calculate additional metrics
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        
        print("\n" + "📊"*20)
        print("MODEL EVALUATION METRICS")
        print("📊"*20)
        print(f"Loss (MSE): {loss:.4f}")
        print(f"R² Score: {r2:.4f}")
        print(f"Mean Absolute Error: {mae:.4f}")
        print(f"Root Mean Squared Error: {rmse:.4f}")
        
        return {
            'loss': loss,
            'r2': r2,
            'mae': mae,
            'rmse': rmse,
            'predictions': y_pred
        }
    
    def plot_training_history(self):
        """
        Plot training history
        """
        if self.history is None:
            print("❌ No training history found")
            return
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        
        # Loss plot
        axes[0].plot(self.history.history['loss'], label='Training Loss')
        if 'val_loss' in self.history.history:
            axes[0].plot(self.history.history['val_loss'], label='Validation Loss')
        axes[0].set_title('Model Loss')
        axes[0].set_xlabel('Epochs')
        axes[0].set_ylabel('Loss')
        axes[0].legend()
        
        # R2 Score plot
        axes[1].plot(self.history.history['r2_score'], label='Training R²')
        if 'val_r2_score' in self.history.history:
            axes[1].plot(self.history.history['val_r2_score'], label='Validation R²')
        axes[1].set_title('R² Score')
        axes[1].set_xlabel('Epochs')
        axes[1].set_ylabel('R²')
        axes[1].legend()
        
        # MAE plot
        axes[2].plot(self.history.history['mae'], label='Training MAE')
        if 'val_mae' in self.history.history:
            axes[2].plot(self.history.history['val_mae'], label='Validation MAE')
        axes[2].set_title('Mean Absolute Error')
        axes[2].set_xlabel('Epochs')
        axes[2].set_ylabel('MAE')
        axes[2].legend()
        
        plt.tight_layout()
        plt.show()
    
    def predict(self, X):
        """
        Make predictions on new data
        """
        return self.model.predict(X)
    
    def save_model(self, filepath):
        """
        Save the trained model
        """
        self.model.save(filepath)
        print(f"✅ Model saved to {filepath}")
    
    def load_model(self, filepath):
        """
        Load a trained model
        """
        self.model = tf.keras.models.load_model(filepath)
        print(f"✅ Model loaded from {filepath}")
        return self.model

# Main training function
def train_model(X_train, y_train, X_test, y_test):
    """
    Complete model training pipeline
    """
    print("\n" + "🧠"*20)
    print("NEURAL NETWORK TRAINING")
    print("🧠"*20 + "\n")
    
    # Initialize model
    input_dim = X_train.shape[1]
    model = CarPriceModel(input_dim)
    
    # Build model
    model.build_model(architecture='complex')
    
    # Compile model
    model.compile_model(learning_rate=0.001)
    
    # Train model
    history = model.train(
        X_train, y_train,
        X_val=X_test, y_val=y_test,
        epochs=100,
        batch_size=20,
        patience=10
    )
    
    # Plot training history
    model.plot_training_history()
    
    # Evaluate model
    results = model.evaluate(X_test, y_test)
    
    # Save model
    model.save_model('models/car_price_model.h5')
    
    return model, results

if __name__ == "__main__":
    # This will be called from main script
    pass