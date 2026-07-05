# models/classifier.py
# This module handles zero-shot classification to categorize research papers

import streamlit as st
from transformers import pipeline


# Research categories for classification
RESEARCH_CATEGORIES = [
    "Machine Learning",
    "Deep Learning",
    "Computer Vision",
    "Natural Language Processing",
    "Robotics",
    "Cyber Security",
    "Data Mining",
    "Healthcare AI"
]


@st.cache_resource
def load_classifier():
    """Load the zero-shot classification model. Cached so it loads only once."""
    try:
        classifier = pipeline(
            "zero-shot-classification",
            model="facebook/bart-large-mnli"
        )
        return classifier
    except Exception as e:
        print(f"Error loading classifier: {e}")
        return None


def classify_paper(classifier, text):
    """
    Classify a research paper into one of the predefined categories.
    
    Args:
        classifier: The loaded zero-shot classification pipeline
        text (str): The paper title + abstract text
    
    Returns:
        tuple: (category, confidence_score) or ("Unknown", 0.0) on error
    """
    if classifier is None:
        return "Unknown", 0.0
    
    try:
        # Use first 512 characters for faster classification
        short_text = text[:512]
        
        result = classifier(
            short_text,
            candidate_labels=RESEARCH_CATEGORIES
        )
        
        # The first label has the highest score
        top_label = result["labels"][0]
        top_score = result["scores"][0]
        
        return top_label, round(top_score * 100, 2)
    except Exception as e:
        print(f"Classification error: {e}")
        return "Unknown", 0.0
