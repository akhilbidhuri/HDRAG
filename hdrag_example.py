"""
HDRAG: Hypothesis-Driven RAG for real financial reports.

This version keeps the workflow fully local for reasoning and embeddings, but
replaces the toy hardcoded corpus with a real filing ingestion path. By
default, it downloads NVIDIA's FY2025 Form 10-K from the SEC, chunks it,
builds a local Chroma index, and generates more specific hypotheses that are
grounded in retrieved report context before retrieval/scoring begins.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
import re
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urlparse

import httpx
import requests
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma


OLLAMA_MODEL = "llama3.2"
GROQ_MODEL = "llama-3.3-70b-versatile"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_REPORT_SOURCE = (
    "https://www.sec.gov/Archives/edgar/data/1045810/"
    "000104581025000023/nvda-20250126.htm"
)
DEFAULT_QUESTION = (
    "What explains NVIDIA's fiscal 2025 revenue surge, and what evidence in "
    "the filing suggests the growth may or may not be durable?"
)
CHUNK_SIZE = 1400
CHUNK_OVERLAP = 250
INITIAL_CONTEXT_DOC_LIMIT = 5
INITIAL_CONTEXT_CHAR_LIMIT = 6000
HYPOTHESIS_EVIDENCE_DOC_LIMIT = 8
BASE_DIR = Path(__file__).resolve().parent
CACHE_DIR = BASE_DIR / ".cache"
CHROMA_DIR = CACHE_DIR / "chroma"
REQUEST_HEADERS = {
    "User-Agent": "HDRAGResearchDemo/1.0 (educational local analysis)"
}
GROQ_API_BASE = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MIN_REQUEST_INTERVAL_SECONDS = 1.0
GROQ_MAX_RETRIES = 5
GROQ_BACKOFF_SECONDS = 2.0


@dataclass
class ModelResponse:
    content: str


class GroqChatModel:
    def __init__(
        self,
        api_key: str,
        model: str,
        temperature: float,
        max_tokens: int,
        json_mode: bool = False,
        timeout: int = 120,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.json_mode = json_mode
        self.timeout = timeout
        self._last_request_ts = 0.0

    def invoke(self, prompt: str) -> ModelResponse:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": max(self.temperature, 1e-8),
            "max_tokens": self.max_tokens,
        }
        if self.json_mode:
            payload["response_format"] = {"type": "json_object"}

        response = self._post(payload)
        if (
            self.json_mode
            and response.status_code == 400
            and response.headers.get("content-type", "").startswith("application/json")
        ):
            data = response.json()
            error = data.get("error", {})
            if error.get("code") == "json_validate_failed":
                fallback_payload = dict(payload)
                fallback_payload.pop("response_format", None)
                response = self._post(fallback_payload)

        response.raise_for_status()
        data = response.json()
        return ModelResponse(
            content=data["choices"][0]["message"]["content"].strip()
        )

    def _post(self, payload: dict[str, Any]) -> requests.Response:
        times = 0
        for attempt in range(GROQ_MAX_RETRIES + 1):
            elapsed = time.time() - self._last_request_ts
            if elapsed < GROQ_MIN_REQUEST_INTERVAL_SECONDS:
                time.sleep(GROQ_MIN_REQUEST_INTERVAL_SECONDS - elapsed)

            response = requests.post(
                GROQ_API_BASE,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
                timeout=self.timeout,
            )
            self._last_request_ts = time.time()

            if response.status_code != 429 or attempt == GROQ_MAX_RETRIES:
                return response

            retry_after = response.headers.get("Retry-After")
            if retry_after:
                try:
                    wait_seconds = max(float(retry_after), GROQ_MIN_REQUEST_INTERVAL_SECONDS)
                except ValueError:
                    wait_seconds = GROQ_BACKOFF_SECONDS * (2 ** attempt)
            else:
                wait_seconds = GROQ_BACKOFF_SECONDS * (2 ** attempt)

            print(
                f"   Groq rate limit hit. Waiting {wait_seconds:.1f}s before retry "
                f"({attempt + 1}/{GROQ_MAX_RETRIES})..."
            )
            time.sleep(wait_seconds * 2 ** times)
            times += 1

        return response


@dataclass
class Hypothesis:
    text: str
    mechanism: str
    expected_signals: list[str]
    support_query: str
    contradict_query: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "hypothesis": self.text,
            "mechanism": self.mechanism,
            "expected_signals": self.expected_signals,
            "support_query": self.support_query,
            "contradict_query": self.contradict_query,
        }


DRIVER_MAP_PROMPT = ChatPromptTemplate.from_template(
    """
You are extracting financially meaningful facts from a real company filing.

Question:
{question}

Retrieved report context:
{context}

Return ONLY valid JSON with this schema:
{{
  "company": "...",
  "period": "...",
  "facts": ["...", "..."],
  "tensions": ["...", "..."]
}}

Rules:
- Facts must be concrete and report-grounded. Prefer exact figures, business
  segments, expense lines, customer dynamics, supply constraints, margin
  drivers, timing, and management commentary when present.
- Tensions should capture competing explanations, uncertainties, headwinds, or
  disconfirming considerations visible in the excerpts.
- Do not invent facts that are not supported by the retrieved report context.
"""
)

HYPOTHESIS_PROMPT = ChatPromptTemplate.from_template(
    """
You are a forensic financial analyst. Generate exactly 5 competing,
evidence-testable hypotheses for the question below.

Question:
{question}

Driver map:
{driver_map}

Relevant report excerpts:
{context}

Return ONLY valid JSON:
{{
  "hypotheses": [
    {{
      "hypothesis": "...",
      "mechanism": "...",
      "expected_signals": ["...", "..."],
      "support_query": "...",
      "contradict_query": "..."
    }}
  ]
}}

Rules:
- Hypotheses must be genuinely distinct, not paraphrases.
- Each hypothesis must name a concrete mechanism and anchor itself in at least
  one filing detail when possible: segment, product, demand driver, customer
  concentration, pricing, supply, margin, opex line, geography, timing, or
  capital allocation.
- Avoid vague phrases like "market conditions" unless you specify what changed.
- Each "expected_signals" item should describe a report fact that would raise
  confidence in the hypothesis if found.
- support_query and contradict_query must be retrieval-friendly and targeted to
  filing language.
"""
)

SCORING_PROMPT = ChatPromptTemplate.from_template(
    """
You are evaluating a financial hypothesis against retrieved filing evidence.

Question:
{question}

Hypothesis:
{hypothesis}

Mechanism:
{mechanism}

Expected signals:
{expected_signals}

Evidence:
{evidence}

Return ONLY valid JSON:
{{
  "support_score": 0,
  "contradiction_penalty": 0,
  "uncertainty_penalty": 0,
  "confidence": "low",
  "reason": "...",
  "supporting_points": ["...", "..."],
  "contradicting_points": ["...", "..."]
}}

Scoring guidance:
- support_score: 0-100. Higher means the evidence directly supports the
  mechanism with concrete filing details.
- contradiction_penalty: 0-40. Higher means the evidence materially weakens or
  conflicts with the hypothesis.
- uncertainty_penalty: 0-20. Higher means the evidence is thin, indirect, or
  mixed enough that confidence should be reduced.
- Be conservative with penalties when the evidence is clearly strong.
"""
)

SYNTHESIS_PROMPT = ChatPromptTemplate.from_template(
    """
You are a senior equity research analyst.

Question:
{question}

Winning hypothesis:
{hypothesis}

Why it won:
{reason}

Supporting evidence:
{supporting_points}

Contradicting evidence to acknowledge:
{contradicting_points}

Raw evidence excerpts:
{evidence}

Write a concise answer that:
- directly answers the question,
- explains the business mechanism,
- cites the most important report details,
- acknowledges the main caveat if the evidence is mixed.
"""
)


def parse_args() -> argparse.Namespace:
    default_backend = "groq" if os.getenv("GROQ_API_KEY") else "ollama"
    parser = argparse.ArgumentParser(
        description="Run hypothesis-driven RAG on a real financial report."
    )
    parser.add_argument(
        "--backend",
        choices=["ollama", "groq"],
        default=default_backend,
        help="LLM backend for reasoning and synthesis.",
    )
    parser.add_argument(
        "--question",
        default=DEFAULT_QUESTION,
        help="Question to analyze against the report.",
    )
    parser.add_argument(
        "--report-source",
        default=DEFAULT_REPORT_SOURCE,
        help="Local path or URL for an HTML/TXT filing.",
    )
    parser.add_argument(
        "--rebuild-index",
        action="store_true",
        help="Re-embed the report instead of using the cached Chroma index.",
    )
    parser.add_argument(
        "--ollama-model",
        default=OLLAMA_MODEL,
        help="Ollama model name for local runs.",
    )
    parser.add_argument(
        "--groq-model",
        default=GROQ_MODEL,
        help="Groq model name for API runs.",
    )
    return parser.parse_args()


def make_source_id(source: str) -> str:
    digest = hashlib.sha1(source.encode("utf-8")).hexdigest()[:12]
    slug = re.sub(r"[^a-z0-9]+", "-", Path(urlparse(source).path).stem.lower()).strip("-")
    slug = slug or "report"
    return f"{slug}-{digest}"


def parse_json_response(response: Any) -> dict[str, Any]:
    content = response.content if hasattr(response, "content") else str(response)
    content = content.strip()
    if content.startswith("```json"):
        content = content.split("```json", 1)[1].split("```", 1)[0].strip()
    elif content.startswith("```"):
        content = content.split("```", 1)[1].rsplit("```", 1)[0].strip()
    return json.loads(content)


def clean_text(text: str) -> str:
    text = html.unescape(text)
    text = text.replace("\xa0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def html_to_text(raw_html: str) -> str:
    raw_html = re.sub(r"(?is)<!--.*?-->", " ", raw_html)
    raw_html = re.sub(r"(?is)<script.*?>.*?</script>", " ", raw_html)
    raw_html = re.sub(r"(?is)<style.*?>.*?</style>", " ", raw_html)
    raw_html = re.sub(r"(?is)<ix:header.*?>.*?</ix:header>", " ", raw_html)

    block_tags = [
        "</p>",
        "</div>",
        "</tr>",
        "</li>",
        "</section>",
        "</article>",
        "</table>",
        "</h1>",
        "</h2>",
        "</h3>",
        "</h4>",
        "</h5>",
        "</h6>",
        "<br>",
        "<br/>",
        "<br />",
    ]
    for tag in block_tags:
        raw_html = raw_html.replace(tag, f"{tag}\n")

    raw_text = re.sub(r"(?is)<[^>]+>", " ", raw_html)
    raw_text = clean_text(raw_text)

    lines: list[str] = []
    seen_previous = None
    for line in raw_text.splitlines():
        line = re.sub(r"\s+", " ", line).strip()
        if len(line) < 3:
            continue
        if line == seen_previous:
            continue
        seen_previous = line
        lines.append(line)

    return "\n".join(lines)


def read_report_source(report_source: str) -> tuple[str, str]:
    parsed = urlparse(report_source)
    if parsed.scheme in {"http", "https"}:
        response = requests.get(
            report_source,
            headers=REQUEST_HEADERS,
            timeout=30,
        )
        response.raise_for_status()
        return response.text, parsed.path.lower()

    path = Path(report_source).expanduser().resolve()
    raw_text = path.read_text(encoding="utf-8")
    return raw_text, path.suffix.lower()


def load_financial_report(report_source: str) -> list[Document]:
    raw_text, suffix_hint = read_report_source(report_source)
    if suffix_hint.endswith((".htm", ".html")) or "<html" in raw_text[:1000].lower():
        report_text = html_to_text(raw_text)
    else:
        report_text = clean_text(raw_text)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_text(report_text)

    documents = []
    for index, chunk in enumerate(chunks):
        if len(chunk.strip()) < 150:
            continue
        documents.append(
            Document(
                page_content=chunk,
                metadata={
                    "source": report_source,
                    "chunk_id": index,
                },
            )
        )
    return documents


def build_vectorstore(report_source: str, rebuild_index: bool) -> tuple[Chroma, dict[str, str]]:
    source_id = make_source_id(report_source)
    persist_directory = CHROMA_DIR / source_id
    collection_name = f"hdrag-{source_id}"

    if rebuild_index and persist_directory.exists():
        shutil.rmtree(persist_directory)

    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    vectorstore = Chroma(
        collection_name=collection_name,
        persist_directory=str(persist_directory),
        embedding_function=embeddings,
    )

    existing_count = vectorstore._collection.count()
    if existing_count == 0:
        print("   Loading and chunking the financial report...")
        documents = load_financial_report(report_source)
        if not documents:
            raise ValueError("No report text could be loaded from the provided source.")
        print(f"   Embedding {len(documents)} chunks into Chroma...")
        vectorstore.add_documents(documents)
        total_chunks = len(documents)
    else:
        total_chunks = existing_count
        print(f"   Reusing cached Chroma index with {total_chunks} chunks...")

    return vectorstore, {
        "source_id": source_id,
        "persist_directory": str(persist_directory),
        "chunks": str(total_chunks),
    }


def mmr_or_similarity_search(vectorstore: Chroma, query: str, k: int) -> list[Document]:
    if hasattr(vectorstore, "max_marginal_relevance_search"):
        try:
            return vectorstore.max_marginal_relevance_search(query, k=k, fetch_k=max(k * 3, 12))
        except Exception:
            pass
    return vectorstore.similarity_search(query, k=k)


def dedupe_documents(documents: Iterable[Document]) -> list[Document]:
    seen = set()
    unique_docs = []
    for doc in documents:
        key = (doc.page_content, json.dumps(doc.metadata, sort_keys=True))
        if key in seen:
            continue
        seen.add(key)
        unique_docs.append(doc)
    return unique_docs


def format_documents(documents: list[Document], limit: int = 8) -> str:
    formatted = []
    for doc in documents[:limit]:
        chunk_id = doc.metadata.get("chunk_id", "?")
        formatted.append(f"[chunk {chunk_id}] {doc.page_content}")
    return "\n\n".join(formatted)


def truncate_text(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 18].rstrip() + "\n\n[truncated]"


def retrieve_context_bundle(question: str, vectorstore: Chroma) -> tuple[list[Document], str]:
    seed_queries = [
        question,
        f"{question} revenue gross margin operating expenses demand competition",
        "management discussion revenue segment operating income gross margin risk factors demand supply competition",
    ]
    docs: list[Document] = []
    for query in seed_queries:
        docs.extend(mmr_or_similarity_search(vectorstore, query, k=4))

    unique_docs = dedupe_documents(docs)
    selected_docs = unique_docs[:INITIAL_CONTEXT_DOC_LIMIT]
    context = format_documents(selected_docs, limit=INITIAL_CONTEXT_DOC_LIMIT)
    return selected_docs, truncate_text(context, INITIAL_CONTEXT_CHAR_LIMIT)


def extract_driver_map(question: str, context: str, json_llm: Any) -> dict[str, Any]:
    print(f"   Driver map prompt context size: {len(context)} chars")
    start = time.time()
    prompt = DRIVER_MAP_PROMPT.format(question=question, context=context)
    try:
        response = json_llm.invoke(prompt)
    except httpx.ReadTimeout as exc:
        raise RuntimeError(
            "Ollama timed out before returning the driver map. "
            "Your local model is responding too slowly for the current run. "
            "Retry after restarting Ollama, closing memory-heavy apps, or use a "
            "smaller/faster model."
        ) from exc
    print(f"   Driver map generated in {time.time() - start:.1f}s")
    return parse_json_response(response)


def generate_hypotheses(
    question: str,
    context: str,
    driver_map: dict[str, Any],
    json_llm: Any,
) -> list[Hypothesis]:
    start = time.time()
    prompt = HYPOTHESIS_PROMPT.format(
        question=question,
        context=context,
        driver_map=json.dumps(driver_map, indent=2),
    )
    try:
        response = json_llm.invoke(prompt)
    except httpx.ReadTimeout as exc:
        raise RuntimeError(
            "Ollama timed out while generating hypotheses. "
            "Retry with a smaller/faster local model or lighter system load."
        ) from exc
    print(f"   Hypotheses generated in {time.time() - start:.1f}s")
    data = parse_json_response(response)
    items = data.get("hypotheses", [])
    hypotheses = []
    for item in items:
        hypotheses.append(
            Hypothesis(
                text=item["hypothesis"],
                mechanism=item.get("mechanism", ""),
                expected_signals=item.get("expected_signals", []),
                support_query=item["support_query"],
                contradict_query=item["contradict_query"],
            )
        )
    return hypotheses


def retrieve_evidence_for_hypothesis(hypothesis: Hypothesis, vectorstore: Chroma) -> str:
    queries = [
        hypothesis.text,
        hypothesis.support_query,
        hypothesis.contradict_query,
        *hypothesis.expected_signals[:2],
    ]
    docs: list[Document] = []
    for query in queries:
        docs.extend(mmr_or_similarity_search(vectorstore, query, k=3))

    unique_docs = dedupe_documents(docs)
    return format_documents(unique_docs, limit=HYPOTHESIS_EVIDENCE_DOC_LIMIT) or "No relevant evidence found."


def score_hypothesis(
    question: str,
    hypothesis: Hypothesis,
    evidence: str,
    json_llm: Any,
) -> dict[str, Any]:
    start = time.time()
    prompt = SCORING_PROMPT.format(
        question=question,
        hypothesis=hypothesis.text,
        mechanism=hypothesis.mechanism,
        expected_signals=json.dumps(hypothesis.expected_signals),
        evidence=evidence,
    )
    try:
        response = json_llm.invoke(prompt)
    except httpx.ReadTimeout as exc:
        raise RuntimeError(
            "Ollama timed out while scoring a hypothesis. "
            "Retry after reducing concurrent load or using a faster model."
        ) from exc
    print(f"   Scored hypothesis in {time.time() - start:.1f}s")
    result = parse_json_response(response)
    support_score = max(0, min(100, int(result.get("support_score", 0))))
    contradiction_penalty = max(
        0, min(40, int(result.get("contradiction_penalty", 0)))
    )
    uncertainty_penalty = max(
        0, min(20, int(result.get("uncertainty_penalty", 0)))
    )
    final_score = max(0, min(100, support_score - contradiction_penalty - uncertainty_penalty))
    return {
        "hypothesis": hypothesis.text,
        "mechanism": hypothesis.mechanism,
        "expected_signals": hypothesis.expected_signals,
        "score": final_score,
        "support_score": support_score,
        "contradiction_penalty": contradiction_penalty,
        "uncertainty_penalty": uncertainty_penalty,
        "confidence": result.get("confidence", "unknown"),
        "reason": result.get("reason", ""),
        "supporting_points": result.get("supporting_points", []),
        "contradicting_points": result.get("contradicting_points", []),
        "support_query": hypothesis.support_query,
        "contradict_query": hypothesis.contradict_query,
        "evidence": evidence,
    }


def run_hdrag(
    question: str,
    report_source: str,
    json_llm: Any,
    synth_llm: Any,
    vectorstore: Chroma,
) -> dict[str, Any]:
    print(f"\nProcessing question:\n  {question}")
    print("   Retrieving a question-specific context bundle...")
    _, context = retrieve_context_bundle(question, vectorstore)

    print("   Building a driver map from the retrieved filing excerpts...")
    driver_map = extract_driver_map(question, context, json_llm)

    print("   Generating nuanced competing hypotheses...")
    hypotheses = generate_hypotheses(question, context, driver_map, json_llm)
    if not hypotheses:
        return {"error": "Failed to generate hypotheses."}

    print(f"   Generated {len(hypotheses)} hypotheses")
    print("   Retrieving evidence for each hypothesis...")

    evidence_by_hypothesis: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=min(5, len(hypotheses))) as executor:
        future_map = {
            executor.submit(retrieve_evidence_for_hypothesis, hypothesis, vectorstore): hypothesis
            for hypothesis in hypotheses
        }
        for future, hypothesis in future_map.items():
            evidence_by_hypothesis[hypothesis.text] = future.result()

    print("   Scoring hypotheses against supporting and contradicting evidence...")
    scored_results = []
    for hypothesis in hypotheses:
        evidence = evidence_by_hypothesis[hypothesis.text]
        scored_results.append(score_hypothesis(question, hypothesis, evidence, json_llm))

    scored_results.sort(key=lambda item: item["score"], reverse=True)
    winner = scored_results[0]

    print("   Synthesizing final answer...")
    final_answer = synth_llm.invoke(
        SYNTHESIS_PROMPT.format(
            question=question,
            hypothesis=winner["hypothesis"],
            reason=winner["reason"],
            supporting_points="\n".join(f"- {point}" for point in winner["supporting_points"]) or "- None",
            contradicting_points="\n".join(
                f"- {point}" for point in winner["contradicting_points"]
            )
            or "- None",
            evidence=winner["evidence"],
        )
    ).content.strip()

    return {
        "question": question,
        "report_source": report_source,
        "driver_map": driver_map,
        "winning_hypothesis": winner["hypothesis"],
        "winning_score": winner["score"],
        "winning_reason": winner["reason"],
        "winning_confidence": winner["confidence"],
        "final_answer": final_answer,
        "all_hypotheses": scored_results,
    }


def build_llms(
    backend: str,
    ollama_model: str,
    groq_model: str,
) -> tuple[Any, Any]:
    if backend == "groq":
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError(
                "GROQ_API_KEY is not set. Add it to the environment or .env file."
            )
        json_llm = GroqChatModel(
            api_key=api_key,
            model=groq_model,
            temperature=0.2,
            max_tokens=384,
            json_mode=True,
            timeout=120,
        )
        synth_llm = GroqChatModel(
            api_key=api_key,
            model=groq_model,
            temperature=0.2,
            max_tokens=512,
            json_mode=False,
            timeout=120,
        )
        return json_llm, synth_llm

    json_llm = ChatOllama(
        model=ollama_model,
        temperature=0.2,
        num_ctx=4096,
        num_predict=384,
        format="json",
        keep_alive="10m",
        sync_client_kwargs={"timeout": None},
    )
    synth_llm = ChatOllama(
        model=ollama_model,
        temperature=0.2,
        num_ctx=4096,
        num_predict=512,
        keep_alive="10m",
        sync_client_kwargs={"timeout": None},
    )
    return json_llm, synth_llm


def main() -> None:
    load_dotenv(BASE_DIR / ".env")
    args = parse_args()
    print("Initializing HDRAG for real financial reports...")
    print(f"Report source: {args.report_source}")
    print(f"Backend: {args.backend}")

    json_llm, synth_llm = build_llms(
        backend=args.backend,
        ollama_model=args.ollama_model,
        groq_model=args.groq_model,
    )
    vectorstore, cache_info = build_vectorstore(args.report_source, args.rebuild_index)

    result = run_hdrag(
        question=args.question,
        report_source=args.report_source,
        json_llm=json_llm,
        synth_llm=synth_llm,
        vectorstore=vectorstore,
    )

    if "error" in result:
        print(f"\nERROR: {result['error']}")
        return

    print("\n" + "=" * 88)
    print("HDRAG RESULT")
    print("=" * 88)
    print(f"Question: {result['question']}\n")
    print("Driver map:")
    print(json.dumps(result["driver_map"], indent=2))
    print(
        f"\nWinning hypothesis ({result['winning_score']}/100, "
        f"{result['winning_confidence']} confidence):"
    )
    print(result["winning_hypothesis"])
    print(f"Reason: {result['winning_reason']}\n")
    print("Final answer:")
    print(result["final_answer"])
    print("\nAll hypotheses:")
    for index, item in enumerate(result["all_hypotheses"], start=1):
        print(f"{index}. [{item['score']}/100] {item['hypothesis']}")
        print(
            "   Components: "
            f"support={item['support_score']}, "
            f"contradictions=-{item['contradiction_penalty']}, "
            f"uncertainty=-{item['uncertainty_penalty']}"
        )
        print(f"   Mechanism: {item['mechanism']}")
        print(f"   Support query: {item['support_query']}")
        print(f"   Contradict query: {item['contradict_query']}")
        if item["supporting_points"]:
            print(f"   Support: {item['supporting_points'][0]}")
        if item["contradicting_points"]:
            print(f"   Counterpoint: {item['contradicting_points'][0]}")

    print("\nCache:")
    print(f"   Chroma directory: {cache_info['persist_directory']}")
    print(f"   Indexed chunks: {cache_info['chunks']}")


if __name__ == "__main__":
    main()
