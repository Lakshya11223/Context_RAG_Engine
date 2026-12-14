#!/usr/bin/env python3
"""
Reads a PDF and answers questions about it.

How the files are connected:

    web/src/app/api/*/route.ts  --runs-->  process_pdf.py   (this file)
    process_pdf.py  --uses-->  src/para.py             (PARA retrieval)
    process_pdf.py  --uses-->  src/core/llm_client.py  (talks to the LLM)

The website reads whatever this file prints, so we only print JSON.

Usage:
    python process_pdf.py <pdf> summarize
    python process_pdf.py <pdf> ask "question" [strategy] [provider]
    python process_pdf.py <pdf> compare "question"
    python process_pdf.py <pdf> benchmark
"""

import json
import os
import sys
import time
from pathlib import Path

import PyPDF2
from dotenv import load_dotenv

from src.core.llm_client import LLMClient, ResilientLLMClient
from src.para import PARARetriever, semantic_chunk_text

load_dotenv(Path(__file__).parent / ".env")


# ----------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------

GROQ_MODELS = ["openai/gpt-oss-120b", "openai/gpt-oss-20b"]
GEMINI_MODELS = ["gemini-3.5-flash-lite", "gemini-3.6-flash"]

STRATEGIES = ["para", "baseline", "reranking", "map_reduce"]

MAX_CONTEXT_CHARS = 16000  # keeps one request inside the free limits
ANSWER_TOKENS = 2000

NOT_FOUND = "The document does not contain information to answer this question."

SYSTEM_PROMPT = (
    "You are a research assistant. Answer using ONLY the given document text. "
    "Read every part with equal attention, including the middle. "
    "Give specific facts and numbers. "
    f'If the answer is not there, say: "{NOT_FOUND}"'
)

# Used by the needle benchmark
NEEDLE_FACT = "The secret code for the research project is ALPHA-7749-OMEGA."
NEEDLE_QUESTION = "What is the secret code for the research project?"
NEEDLE_POSITIONS = [10, 25, 40, 50, 60, 75, 90]  # percent
BENCHMARK_WORDS = 2000  # short enough that nothing gets cut off


# ----------------------------------------------------------------------
# Small helper functions
# ----------------------------------------------------------------------

def read_pdf(path):
    """Get all the text out of a PDF."""
    reader = PyPDF2.PdfReader(path)
    text = ""
    for page in reader.pages:
        text += page.extract_text() + "\n"

    if text.strip() == "":
        raise ValueError("No text found in this PDF. It may be a scanned image.")
    return text.strip()


def split_into_chunks(text, size=400, overlap=50):
    """Cut the text into pieces of `size` words. Neighbours share some words."""
    words = text.split()
    chunks = []

    for start in range(0, len(words), size - overlap):
        chunks.append(" ".join(words[start:start + size]))

    return chunks


def create_llm(provider="groq"):
    """
    Make an LLM client. If one model fails, the next one is tried.
    `provider` says which company to try first.
    """
    groq_key = os.getenv("GROQ_API_KEY")
    gemini_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")

    groq_clients = []
    if groq_key:
        for model in GROQ_MODELS:
            groq_clients.append(LLMClient("groq", model, temperature=0.1, api_key=groq_key))

    gemini_clients = []
    if gemini_key:
        for model in GEMINI_MODELS:
            gemini_clients.append(LLMClient("gemini", model, temperature=0.1, api_key=gemini_key))

    if provider == "gemini":
        clients = gemini_clients + groq_clients
    else:
        clients = groq_clients + gemini_clients

    if not clients:
        raise ValueError("No API key found. Add GROQ_API_KEY or GEMINI_API_KEY to .env")

    return ResilientLLMClient(clients)


def ask_llm(llm, context, question):
    """Send the document text and the question to the LLM."""
    prompt = f"{context[:MAX_CONTEXT_CHARS]}\n\n---\nQuestion: {question}\n\nAnswer:"
    response = llm.generate(prompt, system_prompt=SYSTEM_PROMPT, max_tokens=ANSWER_TOKENS)
    return response.text.strip()


# ----------------------------------------------------------------------
# The 4 strategies. Each one returns (answer, number_of_chunks)
# ----------------------------------------------------------------------

def baseline(llm, text, question):
    """Plain method: give the LLM the document from the start."""
    answer = ask_llm(llm, text, question)
    return answer, 1


def para(llm, text, question):
    """Our method: pick the best chunks, with a bonus for the middle."""
    chunks = semantic_chunk_text(text)
    context, _ = PARARetriever().build_para_context(question, chunks)
    answer = ask_llm(llm, context, question)
    return answer, len(chunks)


def count_matching_words(chunk, question):
    """How many important question words appear in this chunk?"""
    chunk = chunk.lower()
    count = 0
    for word in question.lower().split():
        word = word.strip("?.,!:;\"'()")
        if len(word) > 3 and word in chunk:
            count += 1
    return count


def reranking(llm, text, question):
    """
    Put the most relevant chunks at the START and END,
    and the least relevant ones in the MIDDLE.
    """
    chunks = split_into_chunks(text)

    def relevance(chunk):
        return count_matching_words(chunk, question)

    best_first = sorted(chunks, key=relevance, reverse=True)

    # Keep only as many as fit, so the important ones are never cut off
    selected = []
    length = 0
    for chunk in best_first:
        if length + len(chunk) > MAX_CONTEXT_CHARS - 500:
            break
        selected.append(chunk)
        length += len(chunk) + 2

    front = selected[0::2]       # 1st, 3rd, 5th ... best
    back = selected[1::2][::-1]  # ... 6th, 4th, 2nd best
    context = "\n\n".join(front + back)

    answer = ask_llm(llm, context, question)
    return answer, len(chunks)


def map_reduce(llm, text, question):
    """
    Map: read 4 chunks at a time and note the useful facts.
    Reduce: answer the question from all the notes.
    """
    chunks = split_into_chunks(text)
    notes = []

    for start in range(0, len(chunks), 4):
        group = "\n\n".join(chunks[start:start + 4])
        prompt = (
            f"Write down the facts in this text that help answer: {question}\n"
            f"If there are none, write only NONE.\n\n{group}"
        )
        reply = llm.generate(prompt, max_tokens=ANSWER_TOKENS).text.strip()

        if reply and not reply.upper().startswith("NONE"):
            notes.append(reply)

    if not notes:
        return NOT_FOUND, len(chunks)

    answer = ask_llm(llm, "\n\n".join(notes), question)
    return answer, len(chunks)


# ----------------------------------------------------------------------
# The 4 actions the website can ask for
# ----------------------------------------------------------------------

def answer_question(text, question, strategy="para", provider="groq"):
    start_time = time.time()

    # The website may still send an old name like "combined". Use PARA then.
    if strategy not in STRATEGIES:
        strategy = "para"

    llm = create_llm(provider)

    if strategy == "baseline":
        answer, chunk_count = baseline(llm, text, question)
        explanation = "Gave the document to the LLM from the start"
    elif strategy == "reranking":
        answer, chunk_count = reranking(llm, text, question)
        explanation = "Most relevant chunks placed at the start and end"
    elif strategy == "map_reduce":
        answer, chunk_count = map_reduce(llm, text, question)
        explanation = "Collected facts from small groups, then combined them"
    else:
        answer, chunk_count = para(llm, text, question)
        explanation = "Chose the best chunks, with a bonus for the middle"

    # This is only a rough guess: low if the LLM could not find an answer
    if "does not contain" in answer.lower():
        confidence = 0.2
    else:
        confidence = 0.8

    return {
        "answer": answer,
        "sources": ["PDF Document"],
        "confidence": confidence,
        "strategy_used": strategy,
        "chunks_processed": chunk_count,
        "latency": time.time() - start_time,
        "strategy_explanation": explanation,
    }


def summarize_document(text):
    """Runs when a PDF is uploaded."""
    start_time = time.time()
    llm = create_llm()
    chunks = split_into_chunks(text)
    total = len(chunks)
    summaries = []

    for i in range(total):
        if i < total // 3:
            zone = "beginning"
        elif i >= 2 * total // 3:
            zone = "end"
        else:
            zone = "middle"

        prompt = f"Summarize this text in 1 or 2 sentences:\n\n{chunks[i]}"
        summary = llm.generate(prompt, max_tokens=800).text.strip()

        summaries.append({
            "chunk_id": i + 1,
            "total_chunks": total,
            "zone": zone,
            "position": round(i / total * 100),
            "summary": summary,
            "is_middle": zone == "middle",
        })

    all_summaries = "\n".join(item["summary"] for item in summaries)
    prompt = (
        "Write a 3 or 4 sentence summary of the whole document from these "
        f"section summaries:\n\n{all_summaries[:MAX_CONTEXT_CHARS]}"
    )
    overall = llm.generate(prompt, max_tokens=ANSWER_TOKENS).text.strip()

    return {
        "success": True,
        "total_chunks": total,
        "chunk_summaries": summaries,
        "overall_summary": overall,
        "middle_chunks_count": sum(1 for item in summaries if item["is_middle"]),
        "latency": time.time() - start_time,
    }


def compare_strategies(text, question):
    """Ask the same question with all 4 strategies."""
    start_time = time.time()
    results = []

    for strategy in STRATEGIES:
        try:
            result = answer_question(text, question, strategy)
        except Exception as error:
            # One strategy failing should not stop the others
            result = {"answer": f"Error: {error}", "confidence": 0,
                      "latency": 0, "chunks_processed": 0, "strategy_explanation": ""}

        results.append({
            "strategy": strategy,
            "answer": result["answer"],
            "confidence": result["confidence"],
            "latency": result["latency"],
            "chunks_processed": result["chunks_processed"],
            "explanation": result["strategy_explanation"],
        })

    results.sort(key=lambda item: item["confidence"], reverse=True)

    return {
        "success": True,
        "question": question,
        "comparison": results,
        "best_strategy": results[0]["strategy"],
        "total_latency": time.time() - start_time,
    }


def run_needle_benchmark(text):
    """
    Hide a secret sentence at different places in the document,
    then check whether Baseline and PARA can find it.
    """
    start_time = time.time()
    words = text.split()[:BENCHMARK_WORDS]
    results = []

    for percent in NEEDLE_POSITIONS:
        place = len(words) * percent // 100
        new_words = words[:place] + ["\n\n" + NEEDLE_FACT + "\n\n"] + words[place:]
        new_text = " ".join(new_words)

        # If the LLM fails here, the error is shown instead of a false "not found"
        base = answer_question(new_text, NEEDLE_QUESTION, "baseline")
        ours = answer_question(new_text, NEEDLE_QUESTION, "para")
        base_found = "7749" in base["answer"]
        para_found = "7749" in ours["answer"]

        if percent < 33:
            zone = "beginning"
        elif percent < 67:
            zone = "middle"
        else:
            zone = "end"

        results.append({
            "position_percent": percent,
            "position_zone": zone,
            "baseline_found": base_found,
            "baseline_confidence": base["confidence"],
            "para_found": para_found,
            "para_confidence": ours["confidence"],
            "recovery_success": para_found and not base_found,
            # Old names, so the current website still works. Remove later.
            "combined_found": para_found,
            "combined_confidence": ours["confidence"],
        })

    total = len(results)
    base_accuracy = round(sum(r["baseline_found"] for r in results) / total * 100, 1)
    para_accuracy = round(sum(r["para_found"] for r in results) / total * 100, 1)
    missed = sum(not r["baseline_found"] for r in results)
    recovered = [r["position_percent"] for r in results if r["recovery_success"]]

    return {
        "success": True,
        "needle_fact": NEEDLE_FACT,
        "test_positions": NEEDLE_POSITIONS,
        "results": results,
        "summary": {
            "baseline_accuracy": base_accuracy,
            "para_accuracy": para_accuracy,
            "combined_accuracy": para_accuracy,  # old name, remove later
            "improvement": round(para_accuracy - base_accuracy, 1),
            "dead_zone_positions": recovered,
            "dead_zone_recovery_rate": len(recovered) / missed * 100 if missed else 0,
        },
        "total_latency": time.time() - start_time,
    }


# ----------------------------------------------------------------------
# Start here
# ----------------------------------------------------------------------

def run(arguments):
    if len(arguments) < 2:
        raise ValueError("Usage: process_pdf.py <pdf> <action> [question] [strategy]")

    pdf_path = arguments[0]
    action = arguments[1]
    text = read_pdf(pdf_path)

    if action == "summarize":
        return summarize_document(text)

    if action == "benchmark":
        return run_needle_benchmark(text)

    if action in ("ask", "compare"):
        if len(arguments) < 3:
            raise ValueError("Please give a question")
        question = arguments[2]

        if action == "compare":
            return compare_strategies(text, question)

        strategy = arguments[3] if len(arguments) > 3 else "para"
        provider = arguments[4] if len(arguments) > 4 else "groq"
        return answer_question(text, question, strategy, provider)

    raise ValueError(f"Unknown action: {action}")


if __name__ == "__main__":
    try:
        output = run(sys.argv[1:])
    except Exception as error:
        output = {"success": False, "error": str(error)}

    print(json.dumps(output, indent=2))





