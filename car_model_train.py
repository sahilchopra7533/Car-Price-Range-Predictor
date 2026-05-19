# car_model_train.py - COMPLETELY FIXED
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report
import joblib

def train_and_save_car_model():
    # Load data
    df = pd.read_csv('car_data.csv')
    print(f"Dataset shape: {df.shape}")
    print("\nPrice distribution:")
    print(df['price_category'].value_counts().sort_index())
    
    # Split features and target
    X = df.drop(columns=['price_category'])
    y = df['price_category']
    
    # Define feature types
    numeric_features = ['engine_size', 'horsepower', 'mileage', 'year', 'owners']
    categorical_features = ['fuel_type', 'transmission', 'accident_history']
    
    # Preprocessor
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numeric_features),
            ('cat', OneHotEncoder(drop='first', handle_unknown='ignore'), categorical_features)
        ])
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"\nTraining set: {X_train.shape[0]} samples")
    print(f"Test set: {X_test.shape[0]} samples\n")
    
    # Save test data
    X_test.to_csv("car_X_test.csv", index=False)
    y_test.to_csv("car_y_test.csv", index=False)
    
    # Models for multi-class - NO multi_class parameter here!
    models = {
        'LogisticRegression': LogisticRegression(max_iter=1000, random_state=42),
        'RandomForest': RandomForestClassifier(n_estimators=100, random_state=42),
        'GradientBoosting': GradientBoostingClassifier(n_estimators=100, random_state=42),
        'SVM': SVC(probability=True, kernel='rbf', random_state=42)
    }
    
    best_model = None
    best_score = 0
    best_name = ""
    
    print("===== Training models for Car Price Prediction =====")
    for name, model in models.items():
        pipeline = Pipeline(steps=[('preprocessor', preprocessor), ('classifier', model)])
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        print(f"{name:20} | Accuracy: {acc:.4f}")
        
        if acc > best_score:
            best_score = acc
            best_model = pipeline
            best_name = name
    
    print(f"\n🏆 Best model: {best_name} with accuracy {best_score:.4f}")
    
    # Detailed evaluation
    y_pred_best = best_model.predict(X_test)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred_best, target_names=['Budget', 'Mid', 'Luxury']))
    
    # Save model
    joblib.dump(best_model, "car_best_model.pkl")
    print(f"✅ Saved car_best_model.pkl")

if __name__ == "__main__":
    train_and_save_car_model()