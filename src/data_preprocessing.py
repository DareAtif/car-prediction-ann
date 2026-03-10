import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.model_selection import train_test_split
import seaborn as sns
import matplotlib.pyplot as plt

class DataPreprocessor:
    def __init__(self, filepath):
        """
        Initialize the data preprocessor with the data file path
        """
        self.filepath = filepath
        self.df = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.scaler_X = MinMaxScaler()  # Using MinMaxScaler as in notebook
        self.scaler_y = MinMaxScaler()
        
    def load_data(self):
        """
        Load the pickle file and return dataframe
        """
        try:
            self.df = pd.read_pickle(self.filepath)
            print(f"✅ Data loaded successfully! Shape: {self.df.shape}")
            return self.df
        except Exception as e:
            print(f"❌ Error loading data: {e}")
            return None
    
    def explore_data(self):
        """
        Perform basic EDA
        """
        print("\n" + "="*50)
        print("DATA EXPLORATION")
        print("="*50)
        
        # Display first 5 rows
        print("\n📋 First 5 rows:")
        print(self.df.head())
        
        # Check for missing values
        print("\n🔍 Missing values:")
        print(self.df.isnull().sum())
        
        # Data info
        print("\nℹ️ Data Info:")
        print(self.df.info())
        
        # Statistical summary
        print("\n📊 Statistical Summary:")
        print(self.df.describe())
        
        # Check for outliers using IQR method
        print("\n📈 Checking for outliers...")
        for col in ['Age', 'KM', 'Weight', 'HP', 'CC', 'Price']:
            Q1 = self.df[col].quantile(0.25)
            Q3 = self.df[col].quantile(0.75)
            IQR = Q3 - Q1
            outliers = self.df[(self.df[col] < Q1 - 1.5*IQR) | (self.df[col] > Q3 + 1.5*IQR)]
            print(f"{col}: {len(outliers)} outliers")
    
    def visualize_data(self):
        """
        Create visualizations for data analysis
        """
        fig, axes = plt.subplots(2, 4, figsize=(16, 8))
        axes = axes.ravel()
        
        # Distribution plots for numerical features
        numerical_cols = ['Age', 'KM', 'Weight', 'HP', 'CC', 'Price']
        for i, col in enumerate(numerical_cols):
            sns.histplot(self.df[col], kde=True, ax=axes[i])
            axes[i].set_title(f'Distribution of {col}')
        
        # Boxplot for Age to check outliers (as in notebook)
        plt.figure(figsize=(10, 6))
        sns.boxplot(x='Age', data=self.df)
        plt.title('Boxplot of Age (Checking Outliers)')
        plt.show()
        
        # Correlation heatmap
        plt.figure(figsize=(10, 8))
        sns.heatmap(self.df.corr(), annot=True, cmap='coolwarm', fmt='.2f')
        plt.title('Feature Correlation Heatmap')
        plt.show()
        
    def handle_outliers(self, method='iqr'):
        """
        Handle outliers in the dataset
        """
        df_clean = self.df.copy()
        
        if method == 'iqr':
            for col in ['Age', 'KM', 'Weight', 'HP', 'CC']:
                Q1 = df_clean[col].quantile(0.25)
                Q3 = df_clean[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                
                # Cap the outliers
                df_clean[col] = df_clean[col].clip(lower_bound, upper_bound)
        
        elif method == 'remove':
            # Remove outliers
            for col in ['Age', 'KM', 'Weight', 'HP', 'CC']:
                Q1 = df_clean[col].quantile(0.25)
                Q3 = df_clean[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                
                df_clean = df_clean[(df_clean[col] >= lower_bound) & (df_clean[col] <= upper_bound)]
        
        print(f"✅ Outliers handled using {method} method")
        print(f"Original shape: {self.df.shape}, New shape: {df_clean.shape}")
        self.df = df_clean
        return self.df
    
    def scale_features(self, method='minmax'):
        """
        Scale the features using different scaling methods
        """
        features_to_scale = ['Age', 'KM', 'Weight', 'HP', 'CC']
        
        if method == 'minmax':
            self.df[features_to_scale] = self.scaler_X.fit_transform(self.df[features_to_scale])
            print("✅ Features scaled using MinMaxScaler")
        
        elif method == 'standard':
            scaler = StandardScaler()
            self.df[features_to_scale] = scaler.fit_transform(self.df[features_to_scale])
            print("✅ Features scaled using StandardScaler")
        
        return self.df
    
    def prepare_data(self, target_col='Price', test_size=0.25, random_state=42):
        """
        Split data into training and testing sets
        """
        X = self.df.drop(columns=[target_col])
        y = self.df[target_col]
        
        # Convert target to float32 as in notebook
        y = y.astype('float32')
        
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        
        print(f"\n📊 Data Split Complete:")
        print(f"Training data: {self.X_train.shape}")
        print(f"Testing data: {self.X_test.shape}")
        print(f"Training target: {self.y_train.shape}")
        print(f"Testing target: {self.y_test.shape}")
        
        return self.X_train, self.X_test, self.y_train, self.y_test
    
    def get_feature_names(self):
        """
        Return feature names
        """
        return list(self.df.drop(columns=['Price']).columns)

# Main execution function
def run_data_preprocessing(filepath):
    """
    Complete data preprocessing pipeline
    """
    print("\n" + "🚗"*20)
    print("CAR PRICE PREDICTION - DATA PREPROCESSING")
    print("🚗"*20 + "\n")
    
    # Initialize preprocessor
    preprocessor = DataPreprocessor(filepath)
    
    # Load data
    preprocessor.load_data()
    
    # Check group by Doors as in notebook
    print("\n📊 Group by Doors - Weight max:")
    print(preprocessor.df.groupby("Doors")['Weight'].max())
    
    # Explore data
    preprocessor.explore_data()
    
    # Handle outliers
    preprocessor.handle_outliers(method='iqr')
    
    # Scale features
    preprocessor.scale_features(method='minmax')
    
    # Prepare data for training
    X_train, X_test, y_train, y_test = preprocessor.prepare_data()
    
    return preprocessor, X_train, X_test, y_train, y_test

if __name__ == "__main__":
    # Test the preprocessor
    preprocessor, X_train, X_test, y_train, y_test = run_data_preprocessing(r"D:\Car-Price-Prediction-ANN\data\CarPricesData.pkl")