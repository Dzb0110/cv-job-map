"""
Map yourself: which jobs sit closest to your CV?

  1. Read your CV (cv.txt) and every job description in jobs/
  2. Turn each text into an embedding (a list of 384 numbers that captures meaning).
     Long texts are cut into chunks first, and the chunk embeddings are averaged.
  3. Cosine similarity: how close each job is to your CV (1 = same meaning)
  4. PCA: squash 384 numbers down to 2 so we can draw everything as dots
  5. Save the picture as map.png

Run:
  pip install sentence-transformers scikit-learn matplotlib
  python map_me.py
  python map_me.py --simple     # no model download: word-count method instead
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA

HERE = Path(__file__).parent


# ---------------------------------------------------------------- 1. read
def read_texts():
    cv = (HERE / "cv.txt").read_text(encoding="utf-8")
    jobs = {}
    for f in sorted((HERE / "jobs").glob("*.txt")):
        text = f.read_text(encoding="utf-8")
        title = text.splitlines()[0].replace("(sample job description)", "").strip()
        jobs[title] = text
    return cv, jobs


# ---------------------------------------------------------------- 2. embed
def embed(texts, simple=False):
    if simple:
        # Stand-in when the model can't be downloaded: one number per important
        # word (TF-IDF). It matches words, not meaning.
        from sklearn.feature_extraction.text import TfidfVectorizer
        return TfidfVectorizer(stop_words="english").fit_transform(texts).toarray()

    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("all-MiniLM-L6-v2")  # small, free, runs on a laptop
    # The model only reads about the first 256 tokens (~200 words) of a text.
    # So we cut each text into chunks, embed every chunk, and average them:
    # one vector per text that covers ALL of it.
    vectors = []
    for text in texts:
        chunks = chunk(text)
        chunk_vecs = model.encode(chunks, normalize_embeddings=True)  # (chunks, 384)
        avg = chunk_vecs.mean(axis=0)
        vectors.append(avg / np.linalg.norm(avg))
        print(f"  {len(text.split()):>4} words -> {len(chunks)} chunk(s)")
    return np.array(vectors)                          # shape: (number of texts, 384)


def chunk(text, size=150, overlap=30):
    """Cut a text into pieces of ~150 words, each overlapping the last by 30 words,
    so a sentence cut at the edge still appears whole in one of the chunks."""
    words = text.split()
    if len(words) <= size:
        return [text]
    step = size - overlap
    return [" ".join(words[i:i + size]) for i in range(0, len(words) - overlap, step)]


# ---------------------------------------------------------------- 3. cosine similarity
def cosine(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


# ---------------------------------------------------------------- main
def main():
    simple = "--simple" in sys.argv
    cv, jobs = read_texts()
    titles = list(jobs)
    vectors = embed([cv] + list(jobs.values()), simple=simple)
    cv_vec, job_vecs = vectors[0], vectors[1:]
    print(f"Each text is now {vectors.shape[1]} numbers"
          f" ({'simple word-count method' if simple else 'all-MiniLM-L6-v2 embeddings'}).\n")

    scores = [cosine(cv_vec, v) for v in job_vecs]
    ranking = sorted(zip(titles, scores), key=lambda p: p[1], reverse=True)
    print("How close each job is to your CV (cosine similarity):")
    for rank, (title, s) in enumerate(ranking, 1):
        bar = "█" * max(1, round(s * 30))
        print(f"  {rank:>2}. {title:<36} {s:5.2f}  {bar}")

    # 4. PCA: 384 numbers -> 2 numbers (x, y) per text
    xy = PCA(n_components=2, random_state=0).fit_transform(vectors)
    cv_xy, jobs_xy = xy[0], xy[1:]

    # 5. draw
    fig, ax = plt.subplots(figsize=(10, 7))
    top3 = {t for t, _ in ranking[:3]}
    for (x, y), title, s in zip(jobs_xy, titles, scores):
        best = title in top3
        if best:
            ax.plot([cv_xy[0], x], [cv_xy[1], y], color="#F72585", alpha=0.35, lw=1.5, zorder=1)
        ax.scatter(x, y, s=140 if best else 80, color="#7B2FF7" if best else "#B9B4C7", zorder=2)
        ax.annotate(f"{title} ({s:.2f})", (x, y), xytext=(7, 5), textcoords="offset points",
                    fontsize=9, color="#1E0F33" if best else "#6B5A86")
    ax.scatter(*cv_xy, s=420, marker="*", color="#FF8C42", edgecolor="#1E0F33", zorder=3)
    ax.annotate("YOUR CV", cv_xy, xytext=(9, -14), textcoords="offset points", fontsize=11, fontweight="bold")
    ax.set_title("Map yourself: jobs closest to your CV" + (" (simple word method)" if simple else ""), fontsize=13)
    ax.set_xlabel("PCA direction 1"); ax.set_ylabel("PCA direction 2")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(HERE / "map.png", dpi=150)
    print("\nSaved the picture to map.png (purple = your top 3 matches).")
    print("Note: distance on the picture is approximate; the cosine numbers above are exact.")


if __name__ == "__main__":
    main()
