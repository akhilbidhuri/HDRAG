# HDRAG For Real Financial Reports

This repo contains a **Hypothesis-Driven RAG** demo for real financial reports.

It:
- ingests a real filing or report,
- builds a local Chroma index with Hugging Face embeddings,
- generates competing hypotheses,
- retrieves support and contradiction evidence for each,
- scores them with a structured formula,
- synthesizes a final answer.

The script supports two LLM backends:
- `groq` for fast API inference
- `ollama` for fully local inference

By default, if `GROQ_API_KEY` is available, the script uses `groq`. Otherwise it falls back to `ollama`.

## Current Pipeline

1. Load a report from URL or local HTML/TXT file
2. Parse and chunk the report
3. Build or reuse a local Chroma index
4. Retrieve initial report context for the question
5. Build a driver map from the retrieved context
6. Generate competing hypotheses
7. Retrieve targeted support and contradiction evidence for each hypothesis
8. Score each hypothesis with:

```text
final_score = support_score - contradiction_penalty - uncertainty_penalty
```

9. Rank hypotheses and synthesize the final answer

## Requirements

Install Python dependencies:

```bash
pip install langchain langchain-community langchain-ollama langchain-huggingface langchain-text-splitters chromadb requests python-dotenv
```

## Backend Options

### Option 1: Groq

Fastest option for this script.

Create a `.env` file in the repo root:

```bash
GROQ_API_KEY=your_groq_api_key_here
```

Default Groq model in the script:

```text
llama-3.3-70b-versatile
```

Notes:
- the script includes basic rate-limit handling for Groq
- it adds a small delay between requests
- it retries on `429 Too Many Requests`

### Option 2: Ollama

If you want to run everything locally:

1. Install Ollama from [ollama.com](https://ollama.com)
2. Pull a model:

```bash
ollama pull llama3.2
```

3. Start Ollama:

```bash
ollama serve
```

Notes:
- local inference can be much slower on CPU-only machines
- Groq is usually the better default if you care about speed

## Run

Default run:

```bash
python hdrag_example.py
```

Force Groq:

```bash
python hdrag_example.py --backend groq
```

Force Ollama:

```bash
python hdrag_example.py --backend ollama
```

Use a custom question:

```bash
python hdrag_example.py \
  --question "What does the filing suggest are the biggest risks to NVIDIA's current Data Center growth?"
```

Use a different report source:

```bash
python hdrag_example.py \
  --report-source "https://www.sec.gov/Archives/edgar/data/.../company-10k.htm" \
  --question "What drove the change in gross margin?"
```

Force a full re-embed:

```bash
python hdrag_example.py --rebuild-index
```

Use a custom model:

```bash
python hdrag_example.py --backend groq --groq-model llama-3.3-70b-versatile
python hdrag_example.py --backend ollama --ollama-model llama3.2
```

## Defaults

- Default report: NVIDIA FY2025 Form 10-K from the SEC
- Default embeddings: `sentence-transformers/all-MiniLM-L6-v2`
- Default Ollama model: `llama3.2`
- Default Groq model: `llama-3.3-70b-versatile`

## Notes

- The script currently supports **HTML/TXT** financial reports directly.
- SEC filings work well because the HTML is publicly accessible and structured enough for lightweight parsing.
- The first run is slower because embeddings and the Chroma index must be built.
- Cached indexes are stored under `.cache/chroma/`.
- The current code still uses the deprecated `langchain_community.vectorstores.Chroma` import, so you may see a warning until it is migrated to `langchain_chroma`.
- Groq is much faster for this workflow, but free-tier rate limits still apply.
- Ollama keeps the workflow local, but large reasoning steps can be slow on CPU.

## Security

- `.env` is ignored by git via `.gitignore`
- do not commit API keys into source files or screenshots
