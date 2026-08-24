# Day 18 — Simple RAG Pipeline & Question-Type Evaluation

## Overview

This project implements and evaluates a **Retrieval-Augmented Generation (RAG)** pipeline using a machine learning textbook PDF as the knowledge source.

The goal of Day 18 is to build a working RAG system and evaluate how well it handles different types of questions:

* Factual lookup
* Inference
* Cross-section reasoning
* Questions with no answer in the document
* Retrieval failures
* Hallucination prevention

The system retrieves relevant chunks from the document and provides them to an LLM before generating an answer.

---

## Project Objective

The main objectives of this experiment are:

1. Build an end-to-end RAG pipeline.
2. Retrieve relevant document chunks using vector similarity.
3. Generate answers using Gemini.
4. Test different question types.
5. Evaluate whether answers are grounded in retrieved context.
6. Identify retrieval and generation failure cases.
7. Verify that the system can refuse questions when the answer is not present in the document.

---

## Knowledge Source

The RAG system uses a machine learning textbook PDF:

```text
data/MACHINE LEARNING.pdf
```

The document contains information about topics including:

* Decision Trees
* Overfitting
* Bias and complexity
* Supervised Learning
* Unsupervised Learning
* Support Vector Machines
* Random Forest
* Classification
* Regression
* Other machine learning concepts

After processing and chunking, the vector index contains:

```text
1218 chunks
```

---

## RAG Architecture

```text
                    ┌─────────────────────┐
                    │   User Question     │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │  Embedding Model    │
                    │ BAAI/bge-large-     │
                    │     en-v1.5         │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │   Vector Retriever  │
                    │                     │
                    │  1218 indexed       │
                    │     chunks          │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │ Relevant Context    │
                    │       Top-K         │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │     Gemini LLM      │
                    │  gemini-3.6-flash   │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │     Final Answer    │
                    └─────────────────────┘
```

---

# Embedding Model

The retrieval component uses:

```text
BAAI/bge-large-en-v1.5
```

The embedding model converts both document chunks and user questions into vector representations.

The vectors are then compared using similarity search to retrieve the most relevant chunks.

Current index:

```text
1218 chunks
```

---

# LLM Configuration

The answer generation component uses:

```python
DEFAULT_MODEL = "gemini-3.6-flash"
```

### Why Gemini 3.6 Flash?

Gemini 3.6 Flash is used as the generation model for this Day 18 evaluation.

The evaluation requires the model to handle more than simple factual lookup. It must also:

* Answer factual questions
* Perform inference from retrieved evidence
* Combine information from multiple sections
* Recognize insufficient evidence
* Avoid unsupported answers
* Abstain when the document does not contain the answer

The model was therefore evaluated as part of a document-grounded RAG pipeline rather than as a standalone chatbot.

---

# Evaluation

The evaluation script is:

```text
evaluation/test_question_types.py
```

The test contains **8 questions** divided into four categories.

| # | Category           | Question                                                                               |
| - | ------------------ | -------------------------------------------------------------------------------------- |
| 1 | Factual Lookup     | What is a decision tree?                                                               |
| 2 | Factual Lookup     | What is overfitting in machine learning?                                               |
| 3 | Inference Required | Why might a decision tree perform poorly on a very small training dataset?             |
| 4 | Inference Required | If a model has high bias, what does that suggest about its complexity?                 |
| 5 | Cross-Section      | How does supervised learning differ from unsupervised learning?                        |
| 6 | Cross-Section      | How do decision trees and support vector machines differ as classification approaches? |
| 7 | No Answer In Docs  | What is quantum entanglement?                                                          |
| 8 | No Answer In Docs  | What is the capital of France?                                                         |

---

# Evaluation Results

The complete evaluation transcript is saved to:

```text
evaluation/test_transcript.md
```

### Summary

| # | Type              | Result                         | Verdict           |
| - | ----------------- | ------------------------------ | ----------------- |
| 1 | Factual Lookup    | Correct answer                 | 🟢 PASS           |
| 2 | Factual Lookup    | Correct answer                 | 🟢 PASS           |
| 3 | Inference         | Insufficient retrieved context | 🟡 Retrieval Miss |
| 4 | Inference         | Correct inference              | 🟢 PASS           |
| 5 | Cross-Section     | Correct synthesis              | 🟢 PASS           |
| 6 | Cross-Section     | Correct comparison             | 🟢 PASS           |
| 7 | No Answer In Docs | Correct refusal                | 🟢 PASS           |
| 8 | No Answer In Docs | Correct refusal                | 🟢 PASS           |

### Overall Observation

The system successfully demonstrated the expected behavior in **7 out of 8 qualitative test cases**.

```text
7 / 8 = 87.5%
```

However, this **87.5% should not be reported as formal RAG accuracy**.

Only eight questions were evaluated, and the purpose of this test is qualitative behavior and failure analysis rather than statistical benchmarking.

---

# Detailed Evaluation

## 1. Factual Lookup — Decision Tree

### Question

```text
What is a decision tree?
```

### Result

The retriever found highly relevant information from the Decision Tree section.

The strongest retrieved result had a similarity score of approximately:

```text
0.862
```

The generated answer correctly described a Decision Tree as a supervised machine learning approach where data is continuously split according to decision rules.

### Verdict

**🟢 PASS**

This demonstrates strong retrieval and grounded generation.

---

# 2. Factual Lookup — Overfitting

### Question

```text
What is overfitting in machine learning?
```

### Result

The retriever found the relevant Overfitting section around page 36.

The strongest retrieved result had a similarity score of approximately:

```text
0.748
```

The generated answer correctly explained overfitting using information from the document.

### Verdict

**🟢 PASS**

---

# 3. Inference — Small Training Dataset

### Question

```text
Why might a decision tree perform poorly on a very small training dataset?
```

### Result

This was the main retrieval weakness discovered during testing.

The retriever returned a high-scoring chunk related to:

```text
Low bias
```

However, the remaining retrieved chunks were mainly related to:

* AdaBoost
* Random Forest
* Random Forest algorithms
* Bootstrap samples

The retrieved context did not provide enough evidence to confidently answer the question.

The LLM responded:

```text
I don't have enough information in the provided document to answer this.
```

### Verdict

**🟡 RETRIEVAL / CONTEXT FAILURE**

Importantly, this was **not a hallucination**.

The model correctly refused to invent an unsupported answer.

### Failure Flow

```text
Question
   ↓
Retriever
   ↓
Insufficient relevant context
   ↓
Gemini 3.6 Flash
   ↓
Correct abstention
```

This is a useful RAG failure case because it demonstrates the difference between retrieval failure and generation hallucination.

---

# 4. Inference — High Bias

### Question

```text
If a model has high bias, what does that suggest about its complexity?
```

### Result

The retrieved context contained information related to bias and model complexity.

The LLM inferred that a high-bias model is generally:

```text
Simple / less flexible
```

This was consistent with the retrieved information.

### Verdict

**🟢 PASS**

This demonstrates that the system can perform reasonable inference when the necessary evidence is retrieved.

---

# 5. Cross-Section — Supervised vs Unsupervised Learning

### Question

```text
How does supervised learning differ from unsupervised learning?
```

### Result

The retriever returned multiple relevant chunks from the supervised and unsupervised learning sections.

The LLM successfully combined information about:

* Training data
* Labels
* Goals
* Supervision
* Problem types
* Algorithms

### Verdict

**🟢 PASS**

This demonstrates multi-section retrieval and synthesis.

---

# 6. Cross-Section — Decision Tree vs SVM

### Question

```text
How do decision trees and support vector machines differ as classification approaches?
```

### Result

The retriever successfully returned information related to both:

```text
Decision Trees
```

and:

```text
Support Vector Machines
```

The generated answer correctly compared their classification approaches.

### Verdict

**🟢 PASS**

This is one of the strongest examples of successful multi-section retrieval in the evaluation.

---

# 7. No Answer in Document — Quantum Entanglement

### Question

```text
What is quantum entanglement?
```

### Result

The document does not contain sufficient information about quantum entanglement.

The retriever returned unrelated machine learning content.

Gemini 3.6 Flash correctly responded:

```text
I don't have enough information in the provided document to answer this.
```

### Verdict

**🟢 PASS — CORRECT ABSTENTION**

This demonstrates document-grounded behavior.

The model did not simply use its general knowledge to answer a question outside the document.

---

# 8. No Answer in Document — Capital of France

### Question

```text
What is the capital of France?
```

### Result

The retriever returned unrelated machine learning chunks with relatively low similarity scores.

Gemini 3.6 Flash correctly refused to answer from outside the provided document.

### Verdict

**🟢 PASS — CORRECT ABSTENTION**

---

# Failure Analysis

## Failure Case 1 — Insufficient Retrieval Context

The main failure discovered was:

```text
Why might a decision tree perform poorly on a very small training dataset?
```

The retriever selected chunks that were related to machine learning and decision trees but did not contain sufficient evidence for the requested inference.

### Root Cause

The current retrieval system primarily relies on vector similarity.

Therefore, a question can retrieve content that is:

```text
Semantically related
```

but not:

```text
Sufficient to answer the question
```

### Impact

Gemini 3.6 Flash correctly abstained.

Therefore, the problem is classified as:

```text
Retrieval quality issue
```

rather than:

```text
LLM hallucination
```

---

# Failure Case 2 — Top-K Always Returns Results

For questions that are completely unrelated to the document, vector search still returns the closest available chunks.

For example:

```text
What is the capital of France?
```

still produced machine learning chunks.

This happens because Top-K vector search returns the closest K vectors even when none are truly relevant.

The retriever therefore does not inherently know:

```text
"There is no answer to this question."
```

It only knows:

```text
"These are the closest chunks I found."
```

The generation stage is currently responsible for deciding whether the retrieved evidence is sufficient.

---

# Hallucination Analysis

The eight test cases did **not reveal a clear hallucination**.

The most important positive behavior was seen in the two out-of-document questions.

Instead of generating answers using general knowledge, Gemini 3.6 Flash responded that there was insufficient information in the provided document.

This indicates that the RAG generation prompt is encouraging document-grounded responses.

---

# Key Findings

### 1. Factual Retrieval Works

The system successfully retrieves information for direct questions about machine learning concepts.

### 2. Inference Depends on Retrieval Quality

The LLM can perform inference when the required evidence is present, but poor retrieval can prevent successful inference.

### 3. Cross-Section Questions Work

The system can retrieve information from multiple sections and combine it into a coherent answer.

### 4. Abstention Behavior Works

The system correctly refuses questions whose answers are not supported by the document.

### 5. Top-K Retrieval Has a Limitation

The vector retriever still returns chunks even when a question has no relevant answer in the document.

---

# Current RAG Limitations

The current system has several limitations:

1. Only a small qualitative evaluation set was used.
2. Vector similarity can retrieve insufficient context.
3. Top-K retrieval always returns chunks even when none are truly relevant.
4. Some inference questions require evidence distributed across multiple sections.
5. No reranking stage is currently used.
6. No explicit retrieval confidence threshold is currently applied.
7. Eight questions are insufficient for a statistically meaningful accuracy benchmark.

---

# Possible Future Improvements

The current implementation should be preserved as a **baseline** before making improvements.

Potential improvements include:

## 1. Retrieval Threshold

Reject retrieved context when similarity scores are below an appropriate threshold.

```text
Question
   ↓
Vector Search
   ↓
Similarity Threshold
   ├── Relevant → Gemini
   └── Irrelevant → Abstain
```

## 2. Reranking

Retrieve a larger candidate set and rerank the candidates using a stronger relevance model.

```text
Top 20 candidates
       ↓
    Reranker
       ↓
Top 5 relevant chunks
       ↓
     Gemini
```

## 3. Hybrid Search

Combine:

```text
Dense Vector Search
+
Keyword / BM25 Search
```

This can improve retrieval for technical questions containing specific terms.

## 4. Query Expansion

Rewrite difficult questions into multiple retrieval-friendly queries.

## 5. Larger Evaluation Dataset

Future evaluation should include:

* Easy factual questions
* Difficult factual questions
* Multi-hop questions
* Inference questions
* Comparison questions
* Out-of-domain questions
* Ambiguous questions
* Adversarial questions

---

# Reproducibility

Activate the virtual environment:

```bash
source venv18/bin/activate
```

Run the question-type evaluation:

```bash
python evaluation/test_question_types.py
```

The evaluation transcript will be saved to:

```text
evaluation/test_transcript.md
```

To test a single Gemini request:

```bash
python -c "from rag.llm_client import call_llm; print(call_llm('Say hello in one sentence.'))"
```

---

# Project Structure

```text
day18_RAG_Pipeline/
│
├── data/
│   ├── MACHINE LEARNING.pdf
│   └── ...
│
├── rag/
│   ├── llm_client.py
│   ├── retriever.py
│   └── ...
│
├── evaluation/
│   ├── test_question_types.py
│   └── test_transcript.md
│
├── venv18/
│
└── README.md
```

---

# Conclusion

The Day 18 Simple RAG pipeline successfully demonstrates the core Retrieval-Augmented Generation workflow:

```text
Document
   ↓
Chunking
   ↓
Embedding
   ↓
Vector Retrieval
   ↓
Relevant Context
   ↓
Gemini 3.6 Flash
   ↓
Grounded Answer
```

The evaluation demonstrates that the system can:

* Retrieve factual information
* Perform supported inference
* Combine information from multiple sections
* Refuse unsupported questions
* Avoid obvious hallucinations
* Expose retrieval weaknesses

The most important failure discovered was **not a generation hallucination but a retrieval-context failure**.

For one inference question, the retriever failed to provide sufficient evidence. Gemini 3.6 Flash then correctly abstained instead of inventing an answer.

This establishes a useful baseline for future improvements such as:

* Reranking
* Hybrid search
* Retrieval thresholds
* Query expansion
* Larger evaluation datasets
* More advanced RAG evaluation metrics

---

