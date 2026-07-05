# utils/helper.py
# Helper functions for the Streamlit UI and data processing

import pandas as pd
import io


def load_papers_csv(filepath="data/papers.csv"):
    """
    Load the papers CSV file.
    
    Args:
        filepath (str): Path to the papers CSV
    
    Returns:
        pd.DataFrame or None
    """
    try:
        df = pd.read_csv(filepath)
        return df
    except FileNotFoundError:
        return None
    except Exception as e:
        print(f"Error loading CSV: {e}")
        return None


def format_similarity_score(score):
    """Convert a raw similarity score to a percentage string."""
    return f"{round(float(score) * 100, 1)}%"


def get_score_color(score):
    """
    Return a color based on similarity score for visual feedback.
    
    Args:
        score (float): Similarity score between 0 and 1
    
    Returns:
        str: Hex color code
    """
    score = float(score)
    if score >= 0.7:
        return "#2ecc71"   # Green - high similarity
    elif score >= 0.5:
        return "#f39c12"   # Orange - medium similarity
    else:
        return "#e74c3c"   # Red - low similarity


def filter_results(results, min_score=0.0, category_filter=None):
    """
    Filter search results based on score and category.
    
    Args:
        results (list): List of result dictionaries
        min_score (float): Minimum similarity score
        category_filter (str): Category to filter by (None = all)
    
    Returns:
        list: Filtered results
    """
    filtered = []
    for r in results:
        # Check minimum score
        if float(r["score"]) < min_score:
            continue
        # Check category filter
        if category_filter and category_filter != "All":
            if r.get("category", "") != category_filter:
                continue
        filtered.append(r)
    return filtered


def sort_results(results, sort_by="Similarity Score"):
    """
    Sort results based on the chosen criteria.
    
    Args:
        results (list): List of result dictionaries
        sort_by (str): Sort criteria
    
    Returns:
        list: Sorted results
    """
    if sort_by == "Similarity Score":
        return sorted(results, key=lambda x: float(x["score"]), reverse=True)
    elif sort_by == "Paper Title":
        return sorted(results, key=lambda x: x["title"].lower())
    elif sort_by == "Category":
        return sorted(results, key=lambda x: x.get("category", ""))
    return results


def export_as_txt(results):
    """
    Convert results to a plain text format for download.
    
    Args:
        results (list): List of result dictionaries
    
    Returns:
        str: Text content
    """
    lines = []
    lines.append("=" * 60)
    lines.append("AI Research Paper Intelligence System - Search Results")
    lines.append("=" * 60)
    lines.append("")
    
    for i, r in enumerate(results, 1):
        lines.append(f"Result #{i}")
        lines.append(f"Title      : {r['title']}")
        lines.append(f"Score      : {format_similarity_score(r['score'])}")
        lines.append(f"Category   : {r.get('category', 'N/A')}")
        lines.append(f"Confidence : {r.get('confidence', 'N/A')}%")
        lines.append(f"Summary    : {r.get('summary', 'N/A')}")
        lines.append(f"Keywords   : {', '.join([k for k, _ in r.get('keywords', [])])}")
        lines.append(f"Abstract   : {r.get('abstract', 'N/A')[:300]}...")
        lines.append("-" * 60)
        lines.append("")
    
    return "\n".join(lines)


def export_as_csv(results):
    """
    Convert results to CSV format for download.
    
    Args:
        results (list): List of result dictionaries
    
    Returns:
        bytes: CSV content as bytes
    """
    rows = []
    for r in results:
        rows.append({
            "Title": r["title"],
            "Similarity Score": format_similarity_score(r["score"]),
            "Category": r.get("category", ""),
            "Confidence": r.get("confidence", ""),
            "Summary": r.get("summary", ""),
            "Keywords": ", ".join([k for k, _ in r.get("keywords", [])]),
            "Abstract": r.get("abstract", "")[:500]
        })
    
    df = pd.DataFrame(rows)
    buffer = io.StringIO()
    df.to_csv(buffer, index=False)
    return buffer.getvalue().encode("utf-8")
