# models/keyword.py
# This module handles keyword extraction using KeyBERT

import streamlit as st


@st.cache_resource
def load_keyword_model(_sentence_model):
    """
    Load the KeyBERT model.
    We pass the existing SentenceTransformer model to avoid loading a second one.
    The underscore prefix tells Streamlit not to hash this argument.
    """
    try:
        from keybert import KeyBERT
        kw_model = KeyBERT(model=_sentence_model)
        return kw_model
    except Exception as e:
        print(f"Error loading KeyBERT model: {e}")
        return None


def extract_keywords(kw_model, text, num_keywords=5):
    """
    Extract the top keywords from a piece of text.
    
    Args:
        kw_model: The loaded KeyBERT model
        text (str): The text to extract keywords from
        num_keywords (int): How many keywords to extract
    
    Returns:
        list: List of (keyword, score) tuples
    """
    if kw_model is None:
        return []
    
    try:
        keywords = kw_model.extract_keywords(
            text[:1000],                  # Limit text length for performance
            keyphrase_ngram_range=(1, 3), # Allow 1 to 3 word phrases
            stop_words="english",         # Remove common English words
            top_n=num_keywords
        )
        return keywords
    except Exception as e:
        print(f"Keyword extraction error: {e}")
        return []
