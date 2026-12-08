# Credit Card Fraud Detection Using Machine Learning

## Project Overview
This project uses machine learning to identify potentially fraudulent credit card transactions. It compares Random Forest and Extra Trees classifiers and provides an interactive Streamlit dashboard for predictions and model evaluation.

**Note:** This project uses a synthetic dataset created for demonstration and educational purposes. It does not use real banking or customer data.

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Streamlit
- Joblib

## Dataset
- Total transactions: 12,000
- Legitimate transactions: 11,334
- Fraudulent transactions: 666

## Machine Learning Models
1. Random Forest Classifier
2. Extra Trees Classifier

## Model Performance

| Metric | Random Forest | Extra Trees |
|---|---:|---:|
| Accuracy | 75.38% | 55.29% |
| Precision | 9.97% | 8.11% |
| Recall | 42.86% | 68.42% |
| F1-score | 16.17% | 14.50% |
| ROC-AUC | 64.89% | 64.01% |
| PR-AUC | 10.90% | 11.04% |

Random Forest achieved the higher F1-score and was selected as the best model by the training script.

## Features
- Synthetic transaction data generation
- Fraud detection using machine learning
- Model comparison and evaluation
- Single transaction prediction
- Batch CSV prediction
- Interactive Streamlit dashboard

## How to Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Generate the dataset
```bash
python src/generate_data.py
```

### 3. Train the models
```bash
python train.py
```

### 4. Run a sample prediction
```bash
python predict.py
```

### 5. Launch the dashboard
```bash
streamlit run app.py
```

## Project Structure
```text
02-credit-card-fraud-detection/
├── src/
│   └── generate_data.py
├── data/
├── models/
├── reports/
├── app.py
├── train.py
├── predict.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Learning Outcomes
- Understanding imbalanced classification datasets
- Training and comparing machine learning models
- Evaluating precision, recall, F1-score and ROC-AUC
- Building an interactive ML application using Streamlit

## Author
Machine Learning Project Portfolio
