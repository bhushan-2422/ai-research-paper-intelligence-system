# setup_data.py
# ──────────────────────────────────────────────────────────────────────────
# Run this ONCE after copying your files into the project folder.
#
# What it does:
#   1. Downloads ML-ArXiv-Papers dataset → saves data/papers.csv
#   2. Loads your paper_embeddings.npy   → builds data/paper_faiss.index
#
# You only need to copy:
#   → data/paper_embeddings.npy   (your existing file)
#
# Usage:
#   python setup_data.py
# ──────────────────────────────────────────────────────────────────────────

import os
import numpy as np
import pandas as pd

print("=" * 55)
print("  AI Research Paper System — Data Setup")
print("=" * 55)

os.makedirs("data", exist_ok=True)

# ── Step 1: Check paper_embeddings.npy ────────────────────────────────────
emb_path = "data/paper_embeddings.npy"
if os.path.exists(emb_path):
    print(f"\n[OK]  {emb_path} found")
else:
    print(f"\n[!!]  {emb_path} NOT found.")
    print("      Please copy your paper_embeddings.npy into the data/ folder first.")
    print("      Then run this script again.")
    exit(1)

# ── Step 2: Download / load papers.csv ────────────────────────────────────
csv_path = "data/papers.csv"
if os.path.exists(csv_path):
    print(f"[OK]  {csv_path} already exists — skipping download.")
    df = pd.read_csv(csv_path)
else:
    print("\nDownloading ML-ArXiv-Papers dataset (first 15,000 rows) …")
    print("(This may take a few minutes on first run)\n")
    try:
        from datasets import load_dataset
        dataset = load_dataset("CShorten/ML-ArXiv-Papers", split="train")
        df = pd.DataFrame(dataset)[["title", "abstract"]].head(15000)
        df["paper_text"] = df["title"] + " " + df["abstract"]
        df["paper_text"] = df["paper_text"].str.replace("\n", " ", regex=False).str.strip()
        df.to_csv(csv_path, index=False)
        print(f"[OK]  Saved {len(df)} papers → {csv_path}")
    except ImportError:
        print("[!!]  'datasets' package not installed.")
        print("      Run:  pip install datasets")
        exit(1)
    except Exception as e:
        print(f"[!!]  Error downloading dataset: {e}")
        exit(1)

# ── Step 3: Build FAISS index from embeddings ─────────────────────────────
index_path = "data/paper_faiss.index"
if os.path.exists(index_path):
    print(f"[OK]  {index_path} already exists — skipping index build.")
else:
    print(f"\nBuilding FAISS index from {emb_path} …")
    try:
        import faiss

        # Load the embeddings you generated in project02.py
        embeddings = np.load(emb_path).astype("float32")
        print(f"      Embeddings shape: {embeddings.shape}")

        # Normalise vectors (required for Inner Product = cosine similarity)
        faiss.normalize_L2(embeddings)

        # Create a flat inner-product index (same as project02.py)
        dimension = embeddings.shape[1]          # 384 for all-MiniLM-L6-v2
        index = faiss.IndexFlatIP(dimension)
        index.add(embeddings)

        faiss.write_index(index, index_path)
        print(f"[OK]  FAISS index built ({index.ntotal} vectors) → {index_path}")

    except ImportError:
        print("[!!]  faiss-cpu not installed. Run:  pip install faiss-cpu")
        exit(1)
    except Exception as e:
        print(f"[!!]  Error building FAISS index: {e}")
        exit(1)

# ── Sanity check: make sure row counts match ───────────────────────────────
emb_count = np.load(emb_path).shape[0]
csv_count  = len(df)
if emb_count != csv_count:
    print(f"\n[!!]  WARNING: embeddings have {emb_count} rows but papers.csv has {csv_count} rows.")
    print("      Make sure your paper_embeddings.npy was generated from the same 15,000 papers.")
else:
    print(f"\n[OK]  Row count matches: {emb_count} papers in both files.")

print("\n" + "=" * 55)
print("  Setup complete!")
print("  Run the app with:  streamlit run app.py")
print("=" * 55)
