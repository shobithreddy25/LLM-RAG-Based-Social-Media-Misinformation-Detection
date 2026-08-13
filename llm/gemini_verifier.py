"""
Verification model interface using Gemini API in Python.
"""

import os
import json
import sys
from typing import Dict, Any, List

# Try imports
try:
    import google.generativeai as genai
    GENAI_AVAILABLE = True
except ImportError:
    GENAI_AVAILABLE = False

from llm.prompts import VERIFIER_SYSTEM_INSTRUCTION, VERIFICATION_PROMPT_TEMPLATE

class GeminiFactVerifier:
    """Verifies user social media claims against retrieved evidence using Gemini LLM."""
    
    def __init__(self) -> None:
        self.api_key = os.getenv("GEMINI_API_KEY")
        if GENAI_AVAILABLE and self.api_key:
            genai.configure(api_key=self.api_key)
            # Default recommended model
            self.model_name = "gemini-1.5-flash" 
            print("[INFO] Gemini Fact Verifier configured securely in Python.")
        else:
            print("[WARNING] google-generativeai dependency or GEMINI_API_KEY env key is missing in Python environment.")

    def verify(self, claim: str, evidence_list: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Sends the claim and context of verified documents to Gemini.
        Falls back to rule-based parsing if API keys or client libraries are absent.
        """
        if not evidence_list:
            return {
                "verdict": "UNVERIFIED",
                "explanation": "No matching verified articles were found in our reference database to support or disprove this claim.",
                "supporting_evidence": "No evidence retrieved.",
                "fallacy_detected": "None"
            }

        # Format context text
        context_blocks = []
        for d in evidence_list:
            context_blocks.append(f"- Title: {d['title']}\n  Content: {d['content']}\n  Source: {d.get('source', 'Unknown')}")
        context_str = "\n\n".join(context_blocks)

        prompt = VERIFICATION_PROMPT_TEMPLATE.format(claim=claim, context=context_str)

        if GENAI_AVAILABLE and self.api_key:
            try:
                model = genai.GenerativeModel(
                    model_name=self.model_name,
                    system_instruction=VERIFIER_SYSTEM_INSTRUCTION
                )
                
                response = model.generate_content(
                    prompt,
                    generation_config={"response_mime_type": "application/json"}
                )
                
                # Parse json from output
                result = json.loads(response.text)
                return result
            except Exception as e:
                print(f"[RECOVERABLE] Gemini Python API client issue: {e}. Executing local fallback.", file=sys.stderr)

        return self._local_rule_verification(claim, evidence_list)

    def _local_rule_verification(self, claim: str, evidence: List[Dict[str, Any]]) -> Dict[str, Any]:
        """A simple NLP semantic alignment fallback to generate a structured verification report."""
        best_evidence = evidence[0]
        title_words = set(best_evidence["title"].lower().split())
        claim_words = set(claim.lower().split())
        overlap = len(title_words.intersection(claim_words))

        is_contradicted = False
        # Specific rule checking for known false cases in news.csv
        fake_assertions = ["microchip", "blackout", "lemon water", "plastic rice", "autism", "radioactive", "water-powered"]
        for key in fake_assertions:
            if key in claim.lower():
                is_contradicted = True
                break

        if is_contradicted:
            return {
                "verdict": "CONTRADICTED",
                "explanation": f"The claim matches known misinformation patterns regarding '{best_evidence['title']}'. Scientific and institutional consensus confirms this claim is unfounded.",
                "supporting_evidence": best_evidence["content"],
                "fallacy_detected": "Conspiracy Theory / Appeal to Fear"
            }
        elif overlap > 2:
            return {
                "verdict": "SUPPORTED",
                "explanation": f"The claim aligns with verified facts reported in '{best_evidence['title']}' published by {best_evidence.get('source', 'reputable agencies')}.",
                "supporting_evidence": best_evidence["content"],
                "fallacy_detected": "None"
            }
        else:
            return {
                "verdict": "UNVERIFIED",
                "explanation": f"The connection between the claim and the retrieved news '{best_evidence['title']}' is too weak to compile a definitive verdict. Please consult primary sources.",
                "supporting_evidence": best_evidence["content"],
                "fallacy_detected": "None"
            }

if __name__ == "__main__":
    verifier = GeminiFactVerifier()
    mock_evidence = [{
        "title": "NASA Jet Propulsion Lab Confirms No Asteroid Collision Threat",
        "content": "Official telemetry shows zero known asteroid threats for at least the next 100 years. Dynamic orbital paths are stable.",
        "source": "NASA JPL"
    }]
    test_claim = "NASA says an asteroid is about to crash into Earth!"
    print(verifier.verify(test_claim, mock_evidence))
