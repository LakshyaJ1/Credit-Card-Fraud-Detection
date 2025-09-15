# Credit Card Fraud Detection

A machine learning system for detecting fraudulent credit card transactions using advanced classification techniques and SMOTE oversampling to handle imbalanced data.

## 🎯 Project Overview

This project addresses one of the most challenging problems in financial services: **detecting fraudulent transactions** in highly imbalanced datasets. Credit card fraud represents only ~0.2% of all transactions, making it difficult for traditional machine learning models to learn fraud patterns effectively.

Our solution uses:
- **SMOTE (Synthetic Minority Over-sampling Technique)** from `imbalanced-learn` to generate synthetic fraud samples
- **Random Forest Classifier** for robust pattern recognition
- **Recall-focused evaluation** to minimize missed fraud cases (false negatives)

## 📊 Dataset

This project uses the **Credit Card Fraud Detection** dataset from Kaggle:

- **Source**: [Kaggle - Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- **Size**: 284,807 transactions
- **Features**: 30 columns (V1-V28 anonymized features + Time + Amount + Class)
- **Target**: Binary classification (0 = Legitimate, 1 = Fraudulent)
- **Challenge**: Highly imbalanced (~99.83% legitimate, ~0.17% fraudulent)

### 📥 Dataset Setup
1. Download `creditcard.csv` from Kaggle
2. Place it in the `data/` directory
3. File should be ~150MB with 284,807 rows

## 🚀 Quick Start

### Prerequisites
- Python 3.9+
- Git

### Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/yourusername/credit-card-fraud-detection.git
   cd credit-card-fraud-detection
   ```

2. **Create virtual environment**:
   ```bash
   python -m venv venv
   ```

3. **Activate virtual environment**:
   ```bash
   # Windows
   venv\Scripts\activate

   # macOS/Linux
   source venv/bin/activate
   ```

4. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

5. **Download dataset** and place `creditcard.csv` in `data/` folder

## 💻 Usage

### Training the Model

```bash
python train.py
```

**What happens during training:**
- 📊 Loads and preprocesses the dataset (drops Time column)
- ⚖️ Applies StandardScaler for feature normalization
- 🎯 Uses SMOTE to balance training data (fraud cases increased)
- 🌲 Trains Random Forest classifier
- 📈 Evaluates on original (imbalanced) test data
- 💾 Saves model and scaler to `saved_models/`

### Making Predictions

```bash
python predict.py
```

**Features of the prediction system:**
- 🔍 Demonstrates fraud detection on sample transactions
- 📊 Shows fraud probability scores and risk levels
- 💡 Provides code examples for integration

### Integration Example

```python
from predict import load_artifacts, predict_fraud
import pandas as pd

# Load trained model
model, scaler = load_artifacts()

# Prepare transaction (29 features: V1-V28 + Amount)
transaction = pd.DataFrame({
    'V1': [-1.35], 'V2': [0.88], 'V3': [1.33],  # ... include all V1-V28
    'Amount': [149.62]
})

# Make prediction
prediction, probability = predict_fraud(transaction, model, scaler)

if prediction == 1:
    print(f"🚨 FRAUD DETECTED! Risk score: {probability[1]:.4f}")
else:
    print(f"✅ Legitimate transaction. Risk score: {probability[1]:.4f}")
```

## 📈 Model Evaluation

### Key Metrics Focus

Our model prioritizes **RECALL** above all other metrics because:

- **False Negatives are Costly**: Missing a fraudulent transaction can result in significant financial losses
- **False Positives are Manageable**: Flagging legitimate transactions for review is acceptable
- **Business Impact**: Better to err on the side of caution

### Expected Performance

With proper training, the model typically achieves:
- **High Recall (>90%)** for fraud detection
- **Reasonable Precision** to minimize false alarms  
- **Strong F1-Score** balancing precision and recall
- **Robust Performance** on real-world imbalanced data

### Evaluation Metrics

The training script provides comprehensive evaluation:
- ✅ **Accuracy Score**: Overall prediction correctness
- 🎯 **Precision Score**: How many predicted frauds are actually fraudulent
- ⭐ **Recall Score**: How many actual frauds are correctly identified (MOST IMPORTANT)
- ⚖️ **F1 Score**: Harmonic mean of precision and recall
- 📊 **Classification Report**: Per-class performance breakdown
- 📋 **Confusion Matrix**: Detailed true/false positive/negative breakdown

## 🧠 Technical Details

### Why SMOTE?

Traditional approaches to imbalanced data (like simple oversampling or undersampling) often fail because:
- **Oversampling**: Creates exact duplicates, leading to overfitting
- **Undersampling**: Loses valuable information from majority class

**SMOTE generates synthetic minority class samples** by:
1. Finding k-nearest neighbors for each fraud case
2. Creating new synthetic samples along the lines between neighbors
3. Preserving the decision boundary while increasing minority class representation

### Algorithm Choice: Random Forest

We chose Random Forest because:
- **Handles imbalanced data well** after SMOTE preprocessing
- **Robust against overfitting** with built-in regularization
- **Provides feature importance** for interpretability
- **Fast prediction** for real-time fraud detection
- **No hyperparameter sensitivity** for most use cases

## 📁 Project Structure

```
credit-card-fraud-detection/
├── data/
│   └── creditcard.csv          # Dataset (download separately)
├── saved_models/
│   ├── fraud_detection_model.joblib  # Trained model
│   └── scaler.joblib          # Feature scaler
├── train.py                   # Training pipeline
├── predict.py                 # Prediction interface
├── requirements.txt           # Python dependencies
├── README.md                  # This file
└── .gitignore                # Git ignore rules
```

## 🔧 Technologies Used

- **Python 3.9+**: Core programming language
- **pandas**: Data manipulation and analysis
- **numpy**: Numerical computing and array operations
- **scikit-learn**: Machine learning algorithms and evaluation metrics
- **imbalanced-learn**: SMOTE and other imbalanced data techniques
- **joblib**: Efficient model serialization and persistence

## 🚨 Important Notes

### For Production Use:
- **Monitor model performance** regularly as fraud patterns evolve
- **Retrain periodically** with new data
- **Implement human review** for high-risk transactions
- **Set appropriate thresholds** based on business risk tolerance

### Limitations:
- Model trained on 2013-2014 data may not capture modern fraud patterns
- Requires periodic retraining with fresh data
- Anonymous features (V1-V28) limit interpretability

## 🤝 Contributing

1. Fork the repository
2. Create feature branch (`git checkout -b feature/improvement`)
3. Commit changes (`git commit -am 'Add new feature'`)
4. Push to branch (`git push origin feature/improvement`)
5. Create Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- Dataset provided by Kaggle and the Machine Learning Group at ULB
- Built using scikit-learn and imbalanced-learn libraries
- Inspired by real-world challenges in financial fraud detection