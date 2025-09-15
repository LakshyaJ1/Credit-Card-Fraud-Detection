#!/usr/bin/env python3
"""
Credit Card Fraud Detection - Prediction Script
==============================================

This script loads the trained fraud detection model and demonstrates
how to make predictions on new transaction data.
"""

import pandas as pd
import numpy as np
import joblib
import os

def load_artifacts():
    """
    Load the saved model and scaler from disk.
    
    Returns:
        tuple: Loaded model and scaler
    """
    try:
        model = joblib.load('saved_models/fraud_detection_model.joblib')
        scaler = joblib.load('saved_models/scaler.joblib')
        print("✅ Successfully loaded model and scaler")
        return model, scaler
    except FileNotFoundError as e:
        print(f"❌ Error loading artifacts: {e}")
        print("Please run train.py first to create the saved models")
        return None, None

def predict_fraud(transaction_data, model, scaler):
    """
    Predict whether a transaction is fraudulent.
    
    Args:
        transaction_data (pd.DataFrame or np.array): Transaction features
                                                   (without Time and Class columns)
        model: Trained fraud detection model
        scaler: Fitted scaler from training
    
    Returns:
        tuple: Prediction (0=legitimate, 1=fraud) and probability
    """
    try:
        # Convert to DataFrame if numpy array
        if isinstance(transaction_data, np.ndarray):
            # Create column names for the features (V1-V28 + Amount)
            feature_names = [f'V{i}' for i in range(1, 29)] + ['Amount']
            transaction_data = pd.DataFrame([transaction_data], columns=feature_names)
        
        # Apply the same scaling as during training
        transaction_scaled = scaler.transform(transaction_data)
        
        # Make prediction
        prediction = model.predict(transaction_scaled)[0]
        probability = model.predict_proba(transaction_scaled)[0]
        
        return prediction, probability
    
    except Exception as e:
        print(f"❌ Error during prediction: {str(e)}")
        return None, None

def create_sample_transactions():
    """
    Create sample transaction data for demonstration.
    
    Returns:
        list: List of sample transactions
    """
    # Sample legitimate transaction (typical values)
    legitimate_transaction = np.array([
        -1.35, 0.88, 1.33, -0.17, 0.36, -0.48, -0.23, 0.14, -0.55, -0.23,
        -0.27, 0.39, 0.23, -0.11, 0.65, -0.22, 0.17, -0.33, -0.11, 0.28,
        -0.21, -0.19, 0.35, 0.11, 0.17, -0.44, 0.45, -0.29,  # V1-V28
        149.62  # Amount
    ])
    
    # Sample potentially fraudulent transaction (unusual patterns)
    fraudulent_transaction = np.array([
        -2.31, 1.95, -1.61, 3.99, -0.52, -1.43, -2.58, 1.39, -2.77, -2.89,
        -0.25, -2.10, 0.52, -0.25, -0.48, 1.42, -2.54, 1.39, -1.32, 0.14,
        -0.41, 0.16, 0.25, -0.01, 0.28, 0.23, 0.71, 0.11,  # V1-V28
        1.00  # Small amount (common in fraud)
    ])
    
    # Another legitimate transaction with different pattern
    legitimate_transaction_2 = np.array([
        0.15, -0.33, 1.10, 0.25, -0.11, 0.55, -0.85, 0.33, -0.22, 0.15,
        0.88, -0.25, -0.45, 0.85, -0.55, 0.22, -0.15, 0.35, 0.88, -0.22,
        0.15, 0.33, -0.55, 0.85, -0.22, 0.15, 0.88, -0.33,  # V1-V28
        67.88  # Amount
    ])
    
    return [
        ("💳 Legitimate Transaction #1", legitimate_transaction),
        ("🚨 Potentially Fraudulent Transaction", fraudulent_transaction),
        ("💳 Legitimate Transaction #2", legitimate_transaction_2)
    ]

def demonstrate_predictions():
    """
    Demonstrate fraud prediction on sample transactions.
    """
    print("\n" + "="*60)
    print("🔍 FRAUD DETECTION DEMO")
    print("="*60)
    
    # Load artifacts
    model, scaler = load_artifacts()
    if model is None or scaler is None:
        return
    
    # Create sample transactions
    sample_transactions = create_sample_transactions()
    
    print("\nAnalyzing sample transactions:")
    print("-" * 50)
    
    for transaction_name, transaction_data in sample_transactions:
        print(f"\n{transaction_name}")
        print(f"Amount: ${transaction_data[-1]:.2f}")
        
        # Make prediction
        prediction, probability = predict_fraud(transaction_data, model, scaler)
        
        if prediction is not None:
            if prediction == 1:
                result_emoji = "🚨"
                result_text = "FRAUDULENT"
                confidence = probability[1]
            else:
                result_emoji = "✅"
                result_text = "LEGITIMATE"
                confidence = probability[0]
            
            print(f"Prediction: {result_emoji} {result_text}")
            print(f"Confidence: {confidence:.4f}")
            print(f"Fraud Risk Score: {probability[1]:.4f}")
            
            # Risk level interpretation
            risk_score = probability[1]
            if risk_score < 0.3:
                risk_level = "🟢 LOW"
            elif risk_score < 0.7:
                risk_level = "🟡 MEDIUM"
            else:
                risk_level = "🔴 HIGH"
            
            print(f"Risk Level: {risk_level}")
        else:
            print("❌ Prediction failed!")

def show_usage_example():
    """
    Show how to use the prediction function in code.
    """
    print("\n" + "="*60)
    print("💻 USAGE EXAMPLE")
    print("="*60)
    
    print("""
# How to use this fraud detection system in your application:

# Step 1: Import libraries and functions
import pandas as pd
# Note: Import these functions from this predict.py file
# from predict import load_artifacts, predict_fraud

# Step 2: Load trained model and scaler
model, scaler = load_artifacts()

# Step 3: Prepare transaction data (29 features: V1-V28 + Amount)
transaction = pd.DataFrame({
    'V1': [-1.35], 'V2': [0.88], 'V3': [1.33],  # Include all V1-V28 features
    'Amount': [149.62]
})

# Step 4: Make prediction
prediction, probability = predict_fraud(transaction, model, scaler)

# Step 5: Interpret results
if prediction == 1:
    print(f"🚨 FRAUD DETECTED! Risk score: {probability[1]:.4f}")
else:
    print(f"✅ Legitimate transaction. Risk score: {probability[1]:.4f}")

# Step 6: Set risk thresholds for your business
if probability[1] > 0.8:
    print("🔴 Block transaction immediately")
elif probability[1] > 0.5:
    print("🟡 Flag for manual review")
else:
    print("🟢 Approve transaction")
""")

def main():
    """
    Main prediction demonstration.
    """
    print("🎯 CREDIT CARD FRAUD DETECTION - PREDICTION SYSTEM")
    print("="*70)
    
    # Check if model files exist
    if not os.path.exists('saved_models/fraud_detection_model.joblib'):
        print("❌ Error: Trained model not found!")
        print("📋 Please run train.py first to train and save the model")
        return
    
    try:
        # Run demonstrations
        demonstrate_predictions()
        show_usage_example()
        
        print("\n" + "="*60)
        print("📚 KEY POINTS FOR PRODUCTION USE")
        print("="*60)
        print("• Higher fraud probability (>0.5) indicates potential fraud")
        print("• The model focuses on RECALL to catch as many frauds as possible")
        print("• Some false positives are acceptable - better safe than sorry!")
        print("• Always verify high-risk transactions manually")
        print("• Adjust thresholds based on your business risk tolerance")
        print("• Monitor model performance and retrain regularly")
        
    except Exception as e:
        print(f"❌ Error in prediction script: {str(e)}")

if __name__ == "__main__":
    main()