# models/ner.py
# This module handles Named Entity Recognition using spaCy

import streamlit as st


@st.cache_resource
def load_ner_model():
    """Load the spaCy NER model. Cached so it loads only once."""
    try:
        import spacy
        # Load the English model
        nlp = spacy.load("en_core_web_sm")
        return nlp
    except OSError:
        # If the model is not downloaded, try to download it
        try:
            import subprocess
            import sys
            subprocess.run(
                [sys.executable, "-m", "spacy", "download", "en_core_web_sm"],
                check=True
            )
            import spacy
            nlp = spacy.load("en_core_web_sm")
            return nlp
        except Exception as e:
            print(f"Error loading spaCy model: {e}")
            return None
    except Exception as e:
        print(f"Error loading NER model: {e}")
        return None


def extract_entities(nlp, text):
    """
    Extract named entities from text using spaCy.
    
    Args:
        nlp: The loaded spaCy model
        text (str): The text to extract entities from
    
    Returns:
        dict: Dictionary with entity types as keys and lists of entities as values
    """
    if nlp is None:
        return {}
    
    try:
        # Process the text (limit length for performance)
        doc = nlp(text[:1000])
        
        # We care about these entity types
        entity_types = {
            "ORG": "Organizations",
            "PERSON": "People",
            "GPE": "Countries/Locations",
            "FAC": "Universities/Facilities",
            "PRODUCT": "Products"
        }
        
        entities = {}
        
        for ent in doc.ents:
            if ent.label_ in entity_types:
                label = entity_types[ent.label_]
                if label not in entities:
                    entities[label] = []
                # Avoid duplicates
                if ent.text not in entities[label]:
                    entities[label].append(ent.text)
        
        return entities
    except Exception as e:
        print(f"NER error: {e}")
        return {}
