"""
================================================================================
 DAY 18 - PART 4: CLI - THE FULL RAG PIPELINE
================================================================================
WHAT THIS FILE DOES:
  Ties together everything: you type a question, and it:
    1. RETRIEVES the most relevant chunks from your document (rag/retriever.py)
    2. BUILDS an augmented prompt with that context (rag/prompt_builder.py)
    3. CALLS Gemini to generate a grounded answer (rag/llm_client.py)
    4. PRINTS the answer + which sources it came from

  This is the complete, working, end-to-end Simple RAG pipeline.

HOW TO RUN:
  python rag/cli.py

  Then just type questions. Type "exit" or "quit" to stop.

WHAT YOU'LL SEE FOR EACH QUESTION:
  - The retrieved chunks (with confidence scores) - so you can SEE what
    the LLM was given, not just trust the final answer blindly.
  - The generated answer.
  - A warning if the top retrieval score is low, since that's a sign the
    document probably doesn't actually contain a good answer.
================================================================================
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from retriever import Retriever
from prompt_builder import build_prompt
from llm_client import call_llm

TOP_K = 5
LOW_CONFIDENCE_THRESHOLD = 0.4   # below this, the top match is probably not a good source


def ask(retriever: Retriever, question: str, k: int = TOP_K, verbose: bool = True) -> dict:
    """
    Runs one question through the full pipeline. Returns a dict with
    the question, retrieved chunks, prompt, and answer - useful both
    for the CLI and for the test-case script we'll build next.
    """
    retrieved = retriever.retrieve(question, k=k)
    prompt = build_prompt(question, retrieved)
    answer = call_llm(prompt)

    if verbose:
        print(f"\n{'='*70}")
        print(f"QUESTION: {question}")
        print(f"{'='*70}")
        print("\nRetrieved sources:")
        for i, chunk in enumerate(retrieved, start=1):
            print(f"  [{i}] score={chunk['score']:<6} page={chunk['page_no']} "
                  f"section=\"{chunk['section']}\"")
            if chunk.get("image_path"):
                print(f"      🖼  Open this figure: {chunk['image_path']}")

        top_score = retrieved[0]["score"] if retrieved else 0
        if top_score < LOW_CONFIDENCE_THRESHOLD:
            print(f"\n  ⚠ Low confidence (top score {top_score}) - the document may "
                  f"not actually contain a good answer to this question.")

        print(f"\nANSWER:\n{answer}\n")

    return {"question": question, "retrieved": retrieved, "prompt": prompt, "answer": answer}


def main():
    print("Loading RAG pipeline (this loads the embedding model once)...")
    retriever = Retriever()
    print("\nReady! Type a question about your ML lecture notes (or 'exit' to quit).\n")

    while True:
        question = input("Your question: ").strip()
        if question.lower() in ("exit", "quit"):
            print("Goodbye!")
            break
        if not question:
            continue
        ask(retriever, question)


if __name__ == "__main__":
    main()