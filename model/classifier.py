"""
Prediction interface for the trained Logistic Regression misinformation classifier.
Loads pickles and executes class inference.
"""

import os
import sys
import pickle
from typing import Dict, Any

# Add parent to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.preprocessing import clean_text

class MisinformationClassifier:
    """Class wrapper to load model assets and handle runtime prediction requests."""
    
    def __init__(self, model_dir: str = None) -> None:
        if model_dir is None:
            model_dir = os.path.dirname(os.path.abspath(__file__))
            
        self.model_path = os.path.join(model_dir, "model.pkl")
        self.vectorizer_path = os.path.join(model_dir, "vectorizer.pkl")
        
        self.model = None
        self.vectorizer = None
        self._load_assets()

    def _load_assets(self) -> None:
        """Loads serialized pipeline assets from files."""
        try:
            if os.path.exists(self.model_path) and os.path.exists(self.vectorizer_path):
                with open(self.model_path, "rb") as f:
                    self.model = pickle.load(f)
                with open(self.vectorizer_path, "rb") as f:
                    self.vectorizer = pickle.load(f)
                print("Classifier assets loaded successfully.")
            else:
                print("Trained asset pickles not found. Run model/train_classifier.py first.", file=sys.stderr)
        except Exception as e:
            print(f"Error loading classifier model: {e}", file=sys.stderr)

    def predict(self, raw_post: str) -> Dict[str, Any]:
        """
        Cleans the input text, vectorizes it, and calculates class prediction confidence.

        Args:
            raw_post (str): The raw text of the social media post.

        Returns:
            Dict[str, Any]: Binary classification results with prediction label and confidence.
        """
        if not self.model or not self.vectorizer:
            # Fallback mock/rule-based heuristics if pickles are not yet trained
            return self._fallback_heuristic(raw_post)

        cleaned = clean_text(raw_post)
        vectorized = self.vectorizer.transform([cleaned])
        
        prediction = self.model.predict(vectorized)[0]
        probabilities = self.model.predict_proba(vectorized)[0]
        confidence = float(probabilities[prediction])
        
        # Mapping label: 1 is Real news, 0 is Fake news (misinformation)
        label_string = "REAL" if prediction == 1 else "FAKE"
        
        return {
            "prediction": label_string,
            "confidence": confidence,
            "cleaned_text": cleaned
        }

    def _fallback_heuristic(self, raw_post: str) -> Dict[str, Any]:
        """Provides dynamic fallback heuristic if assets are absent."""
        cleaned = clean_text(raw_post)
        
        # Standard trigger keywords for misinformation
        fake_indicators = [
            "microchip", "solar flare", "lemon water", "plastic rice", "conspiracy",
            "secret", "ban", "ad", "blackout", "cure cancer", "suppress", "toxin"
        ]
        
        score = 0.5
        for word in fake_indicators:
            if word in cleaned:
                score -= 0.15
                
        score = max(0.0, min(1.0, score))
        
        if score < 0.5:
            return {
                "prediction": "FAKE",
                "confidence": round(1.0 - score, 2),
                "cleaned_text": cleaned
            }
        else:
            return {
                "prediction": "REAL",
                "confidence": round(score, 2),
                "cleaned_text": cleaned
            }

if __name__ == "__main__":
    clf = MisinformationClassifier()
    test_claim = "Officials confirm vaccine efficacy is safe and microchip-free"
    print(f"Claim: '{test_claim}'")
    print("Result:", clf.predict(test_claim))
