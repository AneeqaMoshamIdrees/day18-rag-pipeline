"""
================================================================================
 DAY 18 - PART 2: PROMPT CONSTRUCTOR
================================================================================
WHAT THIS FILE DOES:
  Takes the question + the chunks the retriever found, and builds ONE
  structured prompt to send to the LLM. This is the "Augmented" part of
  Retrieval-Augmented Generation - we're augmenting the LLM's knowledge
  with your specific document's content.

WHY THE PROMPT IS STRUCTURED THIS WAY:
  - Each retrieved chunk is clearly numbered and labeled with its SOURCE
    (page number, section) - so the LLM can cite exactly where an answer
    came from, and so a human can verify it later.
  - Explicit instructions tell the LLM to ONLY use the provided context,
    and to say so clearly if the answer isn't in the context. This is
    the main defense against hallucination - without this instruction,
    an LLM will often just answer from its own general training data
    instead of your document, which defeats the purpose of RAG.
  - The question comes LAST, after all the context - this is a common
    prompting pattern that helps the model focus on answering rather
    than getting distracted mid-way through reading the context.
================================================================================
"""

PROMPT_TEMPLATE = """You are a helpful assistant answering questions using ONLY the context provided below, which comes from a machine learning lecture notes document.

RULES:
- Answer using ONLY the information in the CONTEXT section below.
- If the context does not contain enough information to answer the question, say clearly: "I don't have enough information in the provided document to answer this." Do NOT make up an answer.
- When you answer, cite which source(s) you used, like this: (Source: page {{page}}, section "{{section}}").
- Be concise and direct.

CONTEXT:
{context_block}

QUESTION:
{question}

ANSWER:"""


def format_context_block(retrieved_chunks: list) -> str:
    """
    Turns the list of retrieved chunks into numbered, labeled text blocks
    the LLM can read and cite from directly.
    """
    if not retrieved_chunks:
        return "(No relevant context was found in the document for this question.)"

    blocks = []
    for i, chunk in enumerate(retrieved_chunks, start=1):
        blocks.append(
            f"[{i}] (Source: page {chunk['page_no']}, section \"{chunk['section']}\", "
            f"confidence={chunk['score']})\n{chunk['content']}"
        )
    return "\n\n".join(blocks)


def build_prompt(question: str, retrieved_chunks: list) -> str:
    context_block = format_context_block(retrieved_chunks)
    return PROMPT_TEMPLATE.format(context_block=context_block, question=question)


if __name__ == "__main__":
    # Quick manual test with fake retrieved chunks
    fake_chunks = [
        {"content": "Supervised learning uses labeled data to train a model.",
         "page_no": 17, "section": "Supervised Learning", "score": 0.82},
        {"content": "A training set of examples with correct responses is provided.",
         "page_no": 18, "section": "Remarks", "score": 0.71},
    ]
    prompt = build_prompt("What is supervised learning?", fake_chunks)
    print(prompt)