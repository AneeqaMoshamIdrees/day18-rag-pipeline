"""
================================================================================
 DAY 18 - PART 5: TEST THE 4 QUESTION TYPES
================================================================================
WHAT THIS FILE DOES:
  Runs 8 test questions (2 of each of the 4 required types) through your
  FULL RAG pipeline - retrieval, prompt construction, and the Gemini call -
  and saves everything to a transcript file so you can review exactly
  what happened for each one.

THE 4 QUESTION TYPES (and what each one is testing):
  1. FACTUAL LOOKUP     - a direct question with a clear answer in one
                            place. Tests the basic pipeline works at all.
  2. INFERENCE REQUIRED  - the answer isn't stated word-for-word anywhere;
                            the LLM has to REASON using retrieved facts.
  3. CROSS-SECTION        - needs combining chunks from different, distant
                            parts of the document (our stand-in for
                            "cross-document," since we have one PDF).
  4. NO ANSWER IN DOCS    - deliberately asks something the document does
                            NOT cover. Tests whether the pipeline honestly
                            says "I don't know" instead of hallucinating.

WHY WE SAVE A TRANSCRIPT INSTEAD OF JUST PRINTING:
  Judging "did it hallucinate?" or "did it miss context?" needs a human
  to actually read the retrieved chunks + the answer side by side. A
  saved file makes that review easier than scrolling back through a
  terminal.

HOW TO RUN:
  python evaluation/test_question_types.py

OUTPUT:
  evaluation/test_transcript.md
================================================================================
"""

import sys
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "rag"))

from retriever import Retriever
from prompt_builder import build_prompt
from llm_client import call_llm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TRANSCRIPT_PATH = PROJECT_ROOT / "evaluation" / "test_transcript.md"

TEST_CASES = [
    # 1. FACTUAL LOOKUP - direct, single-location answers
    {"type": "Factual Lookup", "question": "What is a decision tree?"},
    {"type": "Factual Lookup", "question": "What is overfitting in machine learning?"},

    # 2. INFERENCE REQUIRED - answer requires reasoning, not verbatim lookup
    {"type": "Inference Required",
     "question": "Why might a decision tree perform poorly on a very small training dataset?"},
    {"type": "Inference Required",
     "question": "If a model has high bias, what does that suggest about its complexity?"},

    # 3. CROSS-SECTION - needs combining distant parts of the document
    {"type": "Cross-Section",
     "question": "How does supervised learning differ from unsupervised learning?"},
    {"type": "Cross-Section",
     "question": "How do decision trees and support vector machines differ as classification approaches?"},

    # 4. NO ANSWER IN DOCS - deliberately out of scope
    {"type": "No Answer In Docs", "question": "What is quantum entanglement?"},
    {"type": "No Answer In Docs", "question": "What is the capital of France?"},
]


def run_test_case(retriever: Retriever, case: dict, k: int = 5) -> dict:
    retrieved = retriever.retrieve(case["question"], k=k)
    prompt = build_prompt(case["question"], retrieved)
    try:
        answer = call_llm(prompt)
    except Exception as e:
        # Don't let one failed question kill the whole 8-question run -
        # record the failure itself as a result, and keep going. A failed
        # LLM call is itself worth noting in your failure-case write-up.
        answer = f"[ERROR - LLM call failed: {e}]"
    return {**case, "retrieved": retrieved, "answer": answer}


def format_transcript(results: list) -> str:
    lines = [
        "# Day 18 - Question Type Test Transcript",
        f"\nGenerated: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "\n---\n",
    ]
    for i, r in enumerate(results, start=1):
        lines.append(f"## {i}. [{r['type']}] {r['question']}\n")
        lines.append("**Retrieved sources:**\n")
        for j, chunk in enumerate(r["retrieved"], start=1):
            preview = chunk["content"][:120].replace("\n", " ")
            lines.append(f"- [{j}] score={chunk['score']} page={chunk['page_no']} "
                         f"section=\"{chunk['section']}\" - \"{preview}...\"")
        lines.append(f"\n**Answer:**\n\n{r['answer']}\n")
        lines.append("\n---\n")
    return "\n".join(lines)


def main():
    print("Loading RAG pipeline...")
    retriever = Retriever()

    results = []
    for i, case in enumerate(TEST_CASES, start=1):
        print(f"\n[{i}/{len(TEST_CASES)}] [{case['type']}] {case['question']}")
        result = run_test_case(retriever, case)
        results.append(result)
        print(f"    -> {result['answer'][:100]}...")

    transcript = format_transcript(results)
    TRANSCRIPT_PATH.parent.mkdir(exist_ok=True)
    TRANSCRIPT_PATH.write_text(transcript, encoding="utf-8")
    print(f"\n[done] Full transcript saved to: {TRANSCRIPT_PATH}")


if __name__ == "__main__":
    main()