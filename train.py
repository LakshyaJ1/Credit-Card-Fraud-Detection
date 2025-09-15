#!/usr/bin/env python3
"""
Credit Card Fraud Detection - Training Script
============================================

This script trains a machine learning model to detect fraudulent credit card transactions.
It handles the imbalanced nature of fraud detection data using SMOTE oversampling.

Dataset Source: Credit Card Fraud Detection dataset from Kaggle
https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

Place the creditcard.csv file in the data/ directory before running this script.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)
from imblearn.over_sampling import SMOTE
import joblib
import os

def load_and_preprocess_data(file_path):
    """
    Load and preprocess the credit card fraud dataset.

    Args:
        file_path (str): Path to the creditcard.csv file

    Returns:
        tuple: Preprocessed features (X) and target (y)
    """
    print("📊 Loading data...")
    df = pd.read_csv(file_path)
    print(f"Dataset shape: {df.shape}")
    print(f"Class distribution:\n{df['Class'].value_counts()}")

    # Drop the Time column as it's not relevant for fraud detection
    df = df.drop(['Time'], axis=1)

    # Separate features and target
    X = df.drop(['Class'], axis=1)  # Features (V1-V28 + Amount)
    y = df['Class']                 # Target (0=legitimate, 1=fraud)

    print(f"Features shape: {X.shape}")
    print(f"Target distribution: {y.value_counts()}")

    return X, y

def scale_features(X_train, X_test):
    """
    Apply StandardScaler to numerical features, particularly the Amount column.

    Args:
        X_train (pd.DataFrame): Training features
        X_test (pd.DataFrame): Test features

    Returns:
        tuple: Scaled training and test features, and fitted scaler
    """
    print("⚖️  Scaling features...")
    scaler = StandardScaler()

    # Fit scaler on training data and transform both train and test
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, scaler

def handle_imbalanced_data(X_train, y_train):
    """
    Apply SMOTE to handle class imbalance in training data.

    Args:
        X_train (np.array): Training features
        y_train (pd.Series): Training target

    Returns:
        tuple: Oversampled training features and target
    """
    print("🎯 Applying SMOTE to handle class imbalance...")
    print(f"Original training set distribution: {pd.Series(y_train).value_counts()}")

    smote = SMOTE(random_state=42)
    X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

    print(f"After SMOTE distribution: {pd.Series(y_train_smote).value_counts()}")

    return X_train_smote, y_train_smote

def train_model(X_train, y_train):
    """
    Train a RandomForestClassifier model.

    Args:
        X_train (np.array): Training features
        y_train (np.array): Training target

    Returns:
        RandomForestClassifier: Trained model
    """
    print("🌲 Training RandomForestClassifier...")
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)
    print("✅ Model training completed!")

    return model

def evaluate_model(model, X_test, y_test):
    """
    Evaluate the trained model on test data.

    Args:
        model: Trained model
        X_test (np.array): Test features
        y_test (pd.Series): Test target
    """
    print("\n" + "="*50)
    print("📈 MODEL EVALUATION RESULTS")
    print("="*50)

    # Make predictions
    y_pred = model.predict(X_test)

    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    print(f"Accuracy Score: {accuracy:.4f}")
    print(f"Precision Score: {precision:.4f}")
    print(f"Recall Score: {recall:.4f} ⭐ (Most important for fraud detection)")
    print(f"F1 Score: {f1:.4f}")

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    print("\nConfusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    print(f"True Negatives (Correct Legitimate): {cm[0][0]}")
    print(f"False Positives (False Fraud Alert): {cm[0][1]}")
    print(f"False Negatives (Missed Fraud): {cm[1][0]} ⚠️")
    print(f"True Positives (Caught Fraud): {cm[1][1]} ✅")

    print("\nConfusion Matrix Layout:")
    print("                Predicted")
    print("               0      1")
    print(f"Actual    0   {cm[0][0]:6d} {cm[0][1]:6d}")
    print(f"          1   {cm[1][0]:6d} {cm[1][1]:6d}")

    print("\nNote: Recall is particularly important for fraud detection")
    print("as we want to minimize false negatives (missed fraud cases).")

def save_artifacts(model, scaler):
    """
    Save the trained model and scaler to disk.

    Args:
        model: Trained model
        scaler: Fitted scaler
    """
    os.makedirs('saved_models', exist_ok=True)

    # Save model
    joblib.dump(model, 'saved_models/fraud_detection_model.joblib')
    print("💾 Model saved to saved_models/fraud_detection_model.joblib")

    # Save scaler
    joblib.dump(scaler, 'saved_models/scaler.joblib')
    print("💾 Scaler saved to saved_models/scaler.joblib")

def main():
    """
    Main training pipeline.
    """
    print("🚀 STARTING CREDIT CARD FRAUD DETECTION TRAINING")
    print("="*60)

    # Check if data file exists
    data_file = 'data/creditcard.csv'
    if not os.path.exists(data_file):
        print(f"❌ Error: {data_file} not found!")
        print("📋 Please download the Credit Card Fraud Detection dataset from Kaggle")
        print("and place creditcard.csv in the data/ directory.")
        return

    try:
        # 1. Load and preprocess data
        X, y = load_and_preprocess_data(data_file)

        # 2. Split data (stratify to maintain class distribution)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=42, stratify=y
        )
        print(f"\n📊 Data split: Train={len(X_train)}, Test={len(X_test)}")

        # 3. Scale features
        X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test)

        # 4. Handle imbalanced data
        X_train_smote, y_train_smote = handle_imbalanced_data(X_train_scaled, y_train)

        # 5. Train model
        model = train_model(X_train_smote, y_train_smote)

        # 6. Evaluate model (using original unbalanced test set)
        evaluate_model(model, X_test_scaled, y_test)

        # 7. Save artifacts
        save_artifacts(model, scaler)

        print("\n🎉 Training pipeline completed successfully!")

    except Exception as e:
        print(f"❌ Error during training: {str(e)}")
        raise

if __name__ == "__main__":
    main()
