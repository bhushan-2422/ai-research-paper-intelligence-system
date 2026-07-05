# models/summarizer.py
# This module handles AI summarization using Facebook's BART model

import streamlit as st
from transformers import pipeline


@st.cache_resource
def load_summarizer():
    """Load the BART summarizer model. Cached so it loads only once."""
    try:
        summarizer = pipeline(
            "summarization",
            model="facebook/bart-large-cnn"
        )
        return summarizer
    except Exception as e:
        print(f"Error loading summarizer: {e}")
        return None


def summarize_text(summarizer, text, max_length=120, min_length=40):
    """
    Generate a summary for the given text.
    
    Args:
        summarizer: The loaded BART pipeline
        text (str): The abstract/text to summarize
        max_length (int): Maximum length of summary
        min_length (int): Minimum length of summary
    
    Returns:
        str: Generated summary or error message
    """
    if summarizer is None:
        return "Summarizer not available."
    
    try:
        # BART has a token limit, so trim very long texts
        if len(text) > 4000:
            text = text[:4000]
        
        result = summarizer(
            text,
            max_length=max_length,
            min_length=min_length,
            do_sample=False
        )
        return result[0]["summary_text"]
    except Exception as e:
        return f"Could not generate summary: {str(e)}"
