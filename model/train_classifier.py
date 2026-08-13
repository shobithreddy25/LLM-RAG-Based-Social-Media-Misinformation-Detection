"""
Training script for TF-IDF + Logistic Regression Misinformation Classifier.
Fits a model on the news.csv dataset and serializes the state to .pkl files.
"""

import os
import sys
import pickle
import pandas as pd
from typing import Dict, Any, Tuple

# Add parent directory to path to import preprocessing
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.preprocessing import clean_text

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

def train_model(dataset_path: str, model_dir: str) -> Tuple[LogisticRegression, TfidfVectorizer, Dict[str, Any]]:
    """
    Loads labeled training data, preprocesses it, trains a Logistic Regression vector pipeline,
    evaluates performance, and returns the trained objects.
    """
    # 1. Load dataset
    print(f"Loading dataset from: {dataset_path}")
    df = pd.read_csv(dataset_path)
    
    if 'text' not in df.columns or 'label' not in df.columns:
        raise ValueError("Dataset must contain 'text' and 'label' columns.")

    # 2. Clean text
    print("Preprocessing claim text...")
    df['clean_text'] = df['text'].apply(clean_text)

    # 3. Split dataset (use simple stratified test split due to small footprint)
    X_train, X_test, y_train, y_test = train_test_split(
        df['clean_text'], 
        df['label'], 
        test_size=0.25, 
        random_state=42, 
        stratify=df['label']
    )

    # 4. Feature Extraction (TF-IDF)
    print("Initializing TF-IDF vectorization...")
    vectorizer = TfidfVectorizer(max_features=1000, ngram_range=(1, 2))
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    # 5. Model Training (Logistic Regression)
    print("Fitting Logistic Regression model...")
    model = LogisticRegression(C=1.0, solver='liblinear', random_state=42)
    model.fit(X_train_vec, y_train)

    # 6. Evaluation
    y_pred = model.predict(X_test_vec)
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    cm = confusion_matrix(y_test, y_pred)

    metrics = {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "confusion_matrix": cm.tolist()
    }

    print("\n--- Model Training Diagnostics ---")
    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1 Score : {f1:.4f}")
    print("Confusion Matrix:\n", cm)
    print("----------------------------------\n")

    # 7. Serialization
    os.makedirs(model_dir, exist_ok=True)
    
    model_path = os.path.join(model_dir, "model.pkl")
    vectorizer_path = os.path.join(model_dir, "vectorizer.pkl")
    
    with open(model_path, "wb") as f:
        pickle.dump(model, f)
    with open(vectorizer_path, "wb") as f:
        pickle.dump(vectorizer, f)
        
    print(f"Saved model components to directory: {model_dir}")
    
    return model, vectorizer, metrics

if __name__ == "__main__":
    current_dir = os.path.dirname(os.path.abspath(__file__))
    data_file = os.path.join(os.path.dirname(current_dir), "dataset", "news.csv")
    train_model(data_file, current_dir)
