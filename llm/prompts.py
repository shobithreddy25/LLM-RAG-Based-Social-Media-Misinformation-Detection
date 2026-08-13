"""
Prompt configurations for LLM Claim Verification.
"""

VERIFIER_SYSTEM_INSTRUCTION = """
You are an expert, objective fact-checking assistant specialized in analyzing social media misinformation and web mining verification. Your purpose is to determine whether a user-submitted claim is likely true, likely false, or needs alternative verification against a set of reliable verified reference documents.
"""

VERIFICATION_PROMPT_TEMPLATE = """
User Claim / Social Media Post:
"{claim}"

Retrieved verified news articles from our Fact-Checking Database (Use only these as absolute ground truth context):
{context}

Based on the provided references, evaluate the claim and return a clean, highly structured JSON mapping matching the schema below:
{{
  "verdict": "CONTRADICTED" or "SUPPORTED" or "UNVERIFIED",
  "explanation": "A concise, conversational, and thorough description explaining the decision, citing specific details from the retrieved articles.",
  "supporting_evidence": "Summary of active details or counterarguments extracted from the articles.",
  "fallacy_detected": "Name of primary logical fallacy if false (e.g., Conspiracy Theory, Appeal to Fear, Post Hoc Fallacy, False Dilemma), or 'None' if real"
}}
"""
