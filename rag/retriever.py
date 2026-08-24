"""
================================================================================
 DAY 18 - PART 1: RETRIEVER
================================================================================
WHAT THIS FILE DOES:
  Given a question (plain text), this module:
    1. Turns it into a vector using the SAME model that embedded your
       document chunks (bge-large-en-v1.5 - your Day 17 best performer).
    2. Searches a FAISS index of all 1218 chunks for the closest matches.
    3. Returns the top-k chunks, each with a CONFIDENCE SCORE (how close
       the match is) and its full metadata (page, section, source file).

WHY WE REUSE bge-large-en-v1.5 SPECIFICALLY:
  Your Day 17 benchmark found this model gave the highest retrieval
  precision (0.750) on this document. The embeddings for it are already
  saved from Step 3 that day - we don't need to recompute anything for
  the DOCUMENT side, only for each new QUESTION as it comes in.

WHAT "CONFIDENCE SCORE" MEANS HERE:
  Our embeddings are normalized, so FAISS's inner product search returns
  a value between 0 and 1 - closer to 1 means the chunk's meaning is
  very close to the question's meaning. It's not a probability, just a
  similarity measure - useful for ranking, and for flagging low-confidence
  retrievals (a sign the document might not actually answer the question).

HOW TO RUN standalone (for testing):
  python rag/retriever.py "what is supervised learning"
================================================================================
"""

import json
import re
import sys
from pathlib import Path

import numpy as np
import faiss

# ------------------------------------------------------------------------
# CONFIG
# ------------------------------------------------------------------------
# Everything this project needs lives INSIDE this project folder now -
# chunks.json, the saved embeddings, and the extracted images were all
# copied in from Day 17, so this script is fully self-contained and will
# work for anyone who clones this project, without needing Day 17 at all.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

CHUNKS_PATH = PROJECT_ROOT / "chunking" / "chunks.json"
EMBEDDINGS_DIR = PROJECT_ROOT / "embeddings" / "bge-large-en-v1.5"
IMAGES_DIR = PROJECT_ROOT / "data" / "images"
RAG_INDEX_DIR = PROJECT_ROOT / "rag" / "index"
INDEX_PATH = RAG_INDEX_DIR / "bge_index.faiss"
CHUNK_IDS_PATH = RAG_INDEX_DIR / "chunk_ids.json"

EMBEDDING_MODEL_ID = "BAAI/bge-large-en-v1.5"
DEFAULT_K = 5


def verify_day17_path():
    """Fails early with a clear message if the copied-in files are missing."""
    if not CHUNKS_PATH.exists():
        raise FileNotFoundError(
            f"\n\n{CHUNKS_PATH} not found.\n"
            f"This project needs chunks.json + the bge-large-en-v1.5 embeddings "
            f"copied in from your Day 17 project. See the setup instructions "
            f"at the top of this file for the copy commands.\n"
        )


def load_chunks() -> dict:
    data = json.loads(CHUNKS_PATH.read_text(encoding="utf-8"))
    return {c["chunk_id"]: c for c in data}


def build_index_if_needed():
    """
    Builds the FAISS index from Step 3's saved bge-large embeddings, but
    only if it doesn't already exist - so we don't rebuild it every run.
    """
    if INDEX_PATH.exists() and CHUNK_IDS_PATH.exists():
        return

    verify_day17_path()

    embeddings_path = EMBEDDINGS_DIR / "embeddings.npy"
    ids_path = EMBEDDINGS_DIR / "chunk_ids.json"
    if not embeddings_path.exists():
        raise FileNotFoundError(
            f"{embeddings_path} not found. Run embeddings/embedding_benchmark.py "
            f"from Day 17 first to generate bge-large-en-v1.5 embeddings."
        )

    print("[retriever] Building FAISS index from saved bge-large embeddings...")
    embeddings = np.load(embeddings_path).astype("float32")
    chunk_ids = json.loads(ids_path.read_text(encoding="utf-8"))

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    RAG_INDEX_DIR.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(INDEX_PATH))
    CHUNK_IDS_PATH.write_text(json.dumps(chunk_ids), encoding="utf-8")
    print(f"[retriever] Index built: {len(chunk_ids)} vectors.")


def resolve_image_path(chunk_content: str):
    """
    For image-type chunks, the content looks like:
      ![Figure 1.4: Supervised learning](images/figure_009.png)
    This pulls out "images/figure_009.png" and turns it into a real,
    directly-openable absolute path inside THIS project's data/ folder.
    Returns None if the chunk isn't an image or the file isn't found.
    """
    match = re.search(r"!\[.*?\]\((images/[^)]+)\)", chunk_content)
    if not match:
        return None
    full_path = PROJECT_ROOT / "data" / match.group(1)
    return str(full_path) if full_path.exists() else None


class Retriever:
    """
    Loads once (model + index), then can answer many retrieve() calls
    cheaply - this avoids reloading the ~1.3GB model on every question.
    """

    def __init__(self):
        from sentence_transformers import SentenceTransformer

        build_index_if_needed()

        print(f"[retriever] Loading embedding model ({EMBEDDING_MODEL_ID})...")
        self.model = SentenceTransformer(EMBEDDING_MODEL_ID)
        self.index = faiss.read_index(str(INDEX_PATH))
        self.chunk_ids = json.loads(CHUNK_IDS_PATH.read_text(encoding="utf-8"))
        self.chunks_by_id = load_chunks()
        print(f"[retriever] Ready. Index has {self.index.ntotal} chunks.")

    def retrieve(self, query: str, k: int = DEFAULT_K) -> list:
        """
        Returns a list of up to k dicts, ranked best-first:
        {chunk_id, content, score, page_no, section, chunk_type, source_file}
        """
        query_vector = self.model.encode(
            [query], normalize_embeddings=True, convert_to_numpy=True
        ).astype("float32")

        scores, row_indices = self.index.search(query_vector, k)

        results = []
        for score, row_idx in zip(scores[0], row_indices[0]):
            if row_idx == -1:
                continue   # FAISS pads with -1 if k > number of vectors
            chunk_id = self.chunk_ids[row_idx]
            chunk = self.chunks_by_id.get(chunk_id, {})
            content = chunk.get("content", "")
            results.append({
                "chunk_id": chunk_id,
                "content": content,
                "score": round(float(score), 4),
                "page_no": chunk.get("page_no"),
                "section": chunk.get("section"),
                "chunk_type": chunk.get("chunk_type"),
                "source_file": chunk.get("source_file"),
                "image_path": resolve_image_path(content) if chunk.get("chunk_type") == "image" else None,
            })
        return results


if __name__ == "__main__":
    query = " ".join(sys.argv[1:]) or "what is supervised learning"
    retriever = Retriever()
    results = retriever.retrieve(query, k=DEFAULT_K)

    print(f"\nQuery: \"{query}\"\n")
    for rank, r in enumerate(results, start=1):
        preview = r["content"][:100].replace("\n", " ")
        print(f"#{rank}  score={r['score']}  page={r['page_no']}  section=\"{r['section']}\"")
        print(f"     \"{preview}...\"\n")