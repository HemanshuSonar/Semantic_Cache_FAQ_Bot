# Semantic Cache for FAQ Bot

A Python reference implementation for answering customer support FAQs using semantic retrieval and a local language model. The system returns a curated answer when a question sufficiently matches a known FAQ and calls Ollama when no eligible match is found.

The project includes a multilingual embedding model, a FAISS index, a command-line demonstration, and a benchmark for measuring the trade-off between cache reuse and incorrect matches.

## Contents

- [Demo video](#demo-video)
- [How it works](#how-it-works)
- [Requirements](#requirements)
- [Getting started](#getting-started)
- [Usage](#usage)
- [Project structure](#project-structure)
- [Configuration](#configuration)
- [Evaluation](#evaluation)
- [Operational considerations](#operational-considerations)
- [What I’d improve next](#what-id-improve-next)
- [Project roadmap](#project-roadmap)
- [Frequently asked questions](#frequently-asked-questions)

## How it works

FAQ questions are encoded into normalized 384-dimensional vectors and loaded into a FAISS inner-product index. Because the vectors are normalized, the inner product represents cosine similarity. The cache checks the highest-scoring candidate against the configured threshold.

```mermaid
flowchart TD
    A[Incoming question] --> B{Cache enabled?}
    B -->|No| G[Generate answer with Ollama]
    B -->|Yes| C{Personal-data heuristic matches?}
    C -->|Yes| G
    C -->|No| D[Embed question and search FAISS]
    D --> E{Score and guards pass?}
    E -->|Yes| F[Return curated FAQ answer]
    E -->|No| G
    F --> H[Log request and return result]
    G --> H
```

The index is built from `data/faq.json`. Generated answers are never added to the shared FAQ index. A negation check and a seven-day in-memory expiry check can reject the top candidate. Expiry timestamps are reset whenever the index is rebuilt.

## Requirements

- Python 3.11 is a reasonable starting point based on the existing local environment artifacts. Other versions have not been verified here.
- Ollama installed and running locally for requests that require generation.
- The `llama3.2:1b` model available in Ollama.
- Internet access for the initial Python dependency and embedding model downloads, unless already cached.

## Getting started

Run the following commands from the repository root.

### 1. Create a virtual environment

Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

macOS or Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### 2. Prepare Ollama

After installing Ollama, download the model:

```bash
ollama pull llama3.2:1b
```

Ensure the Ollama service is running. If it is not already running, start it in a separate terminal with `ollama serve`.

### 3. Run the demo

```bash
python src/demo.py
```

The first run may take longer while Sentence Transformers downloads `paraphrase-multilingual-MiniLM-L12-v2` and the cache is built. The demo exercises a return-policy query, an unrelated question, and an order-number query. Actual results depend on the models and similarity scores.

## Usage

### Call the handler

From the repository root, run a Python script with `src` on the import path, or place the script in `src`.

```python
from main import handle_question

result = handle_question(
    "How does your return policy work?",
    threshold=0.80,
    use_cache=True,
)
print(result)
```

The result contains the following fields.

| Field | Meaning |
| --- | --- |
| `status` | `hit`, `generated`, or `fallback` |
| `answer` | Curated or generated response text |
| `similarity` | Rounded candidate score, or `-1.0` when unavailable or rejected by a guard |
| `faq_id` | FAQ identifier for a hit, otherwise `None` |

Use `use_cache=False` to send every question through the generation path. The model is instructed to answer using the FAQ context and return a fixed fallback message when information is insufficient. Model output can still vary.

### Run the benchmark

```bash
python src/evaluate.py
```

This runs the 100-question test set at five thresholds and prints a JSON summary for each. The benchmark calls Ollama on misses and appends request records to `data/requests.jsonl`, so a full run can take time and increase the log size.

## Project structure

```text
.
├── data/
│   ├── faq.json          # Curated ShopEase questions and answers
│   ├── test_set.json     # 100 questions with expected FAQ IDs
│   └── requests.jsonl    # Append-only request log
├── src/
│   ├── cache.py          # FAISS index, lookup and eligibility checks
│   ├── demo.py           # Command-line demonstration
│   ├── embeddings.py     # Sentence Transformer loading and encoding
│   ├── evaluate.py       # Threshold benchmark and metrics
│   ├── llm.py            # Ollama generation and response cleanup
│   ├── logger.py         # JSON Lines request logging
│   ├── main.py           # Question handling and LLM call counter
│   └── similarity.py     # Pairwise similarity utility
├── requirements.txt      # Python dependencies
└── README.md
```

## Configuration

| Setting | Location | Default |
| --- | --- | --- |
| Similarity threshold | `handle_question` in `src/main.py` | `0.80` |
| Cache enabled | `handle_question` argument | `True` |
| Embedding model | `src/embeddings.py` | `paraphrase-multilingual-MiniLM-L12-v2` |
| Vector dimension | `src/cache.py` | 384 |
| Cache lifetime | `CACHE_TTL_DAYS` in `src/cache.py` | 7 days |
| Generation model | `MODEL_NAME` in `src/llm.py` | `llama3.2:1b` |
| Generation temperature | `src/llm.py` | 0 |

The threshold can be supplied per request. The other settings are currently defined in source. Changing the embedding model requires a compatible vector dimension and a rebuilt index.

### FAQ data

`data/faq.json` contains a `faqs` array. Each entry has an `id`, `category`, `question`, and `answer`. The loader also accepts a top-level array of entries. The evaluation dataset references FAQ IDs through `expected_faq_id`; keep those references aligned when editing the FAQ data. The benchmark currently requires exactly 100 test cases.

## Evaluation

The following results were recorded in the existing project documentation. They describe a local experiment and have not been independently rerun for this README.

### Cache on versus off

At a threshold of 0.80, the recorded comparison used 100 questions over three rounds per configuration, for 600 question executions in total.

| Metric | Cache off | Cache on |
| --- | ---: | ---: |
| Hits | 0 | 15 |
| Misses | 300 | 285 |
| Hit rate | 0% | 5% |
| False hits | 0 | 0 |
| LLM calls | 300 | 285 |
| Mean latency | 292.54 ms | 301.27 ms |

```mermaid
xychart-beta
    title "Mean latency by round (ms)"
    x-axis ["Round 1", "Round 2", "Round 3"]
    y-axis "Milliseconds" 0 --> 350
    bar [305.84, 287.40, 284.38]
    line [302.80, 300.34, 300.68]
```

In the chart, bars represent cache off and the line represents cache on.

The cache reduced LLM calls by 5% in this experiment. Mean latency increased by 8.73 ms (approximately 2.98%), showing that retrieval overhead can outweigh savings on a small workload.

### Threshold comparison

| Threshold | Hit rate | False hits | LLM calls | Mean latency |
| ---: | ---: | ---: | ---: | ---: |
| 0.75 | 16% | 1 | 84 | 325.59 ms |
| 0.80 | 5% | 0 | 95 | 308.80 ms |
| 0.85 | 2% | 0 | 98 | 310.61 ms |
| 0.90 | 2% | 0 | 98 | 311.20 ms |
| 0.95 | 0% | 0 | 100 | 314.64 ms |

```mermaid
xychart-beta
    title "Cache hit rate by similarity threshold"
    x-axis ["0.75", "0.80", "0.85", "0.90", "0.95"]
    y-axis "Hit rate (%)" 0 --> 20
    bar [16, 5, 2, 2, 0]
```

A false hit is counted when the returned FAQ ID differs from the test case's expected ID. The selected threshold of 0.80 had the highest hit rate among the tested thresholds with zero observed false hits. Zero observed false hits does not establish correctness on unseen questions.

### Metric definitions

| Metric | Calculation |
| --- | --- |
| Hit rate | Cache hits divided by total questions, multiplied by 100 |
| False hits | Hits whose FAQ ID differs from the expected ID |
| LLM calls | Number of generation attempts counted by the handler |
| Mean latency | Total measured question-handling time divided by question count |

The benchmark builds the cache before timing questions. Request logging is included in the benchmark's end-to-end timing. The request log's own latency is measured before the log write.

## Operational considerations

- The index and expiry timestamps live in memory. Restarting or rebuilding resets their age. Expired entries are rejected until the index is rebuilt.
- Only the highest-scoring candidate is considered. A rejected candidate does not trigger a search for the next match.
- Personal-data and negation checks use limited heuristics. They can miss cases or reject valid queries.
- Requests are appended to `data/requests.jsonl`, including the original question. The log may contain personal information. Review its contents before sharing or publishing it.
- The `tokens_used` log field is currently recorded as zero and does not measure actual token usage.
- The project exposes Python functions and command-line scripts. It does not include an HTTP service, persistent vector storage, or a deployment configuration.

For a production deployment, evaluate representative traffic, define acceptable false-hit rates, monitor latency and generation failures, and establish appropriate log retention. Persistent expiry, tenant separation, and stage-level profiling remain possible future improvements.


## Demo video

A YouTube walkthrough can show a semantic cache hit, an Ollama response on a miss, and the demonstration summary.

[![Watch the demo on YouTube](https://img.youtube.com/vi/ImyGyjqriq8/hqdefault.jpg)](https://youtu.be/ImyGyjqriq8)

[Watch the demo on YouTube](https://youtu.be/ImyGyjqriq8)

For a local walkthrough in the meantime, run `python src/demo.py` from the repository root.


## Frequently asked questions

### Why is the first run slow?

The embedding model may need to download on first use. The first cache lookup also builds the FAQ index. Ollama may take additional time to load its model on the first generation request.

### Why does a similar question miss the cache?

The highest-scoring FAQ must meet the threshold and pass the eligibility checks. Try comparing the question with the curated FAQ and checking the reported similarity. Lower thresholds can increase incorrect matches.

### Why does the demo fail when it reaches a cache miss?

Generation requires a running Ollama service with `llama3.2:1b` available. Check that the service is running and that the model appears in `ollama list`.

### Can I run without Ollama?

A successful cache hit does not call Ollama. Misses and requests with caching disabled require the generation service, so a complete demo or benchmark needs Ollama.

### Why is the cache slower in the benchmark?

Embedding and retrieval add work to cache-enabled requests. The recorded experiment saved some generation calls while increasing mean latency. Results depend on the workload and hardware.

### Where are request logs written?

The handler appends JSON Lines records to `data/requests.jsonl`. Each record includes the original question and timing information. The file grows as requests are processed.


## What I’d improve next

1. **Expand evaluation coverage.** Add more paraphrases, mixed-language questions, and ambiguous requests. Track false hits alongside hit rate when tuning the threshold.
2. **Profile each stage.** Measure embedding, FAISS lookup, generation, and logging separately to identify where time is spent.
3. **Improve cache refresh.** Define how updated FAQs enter the index and how expired entries are refreshed without restarting the process.
4. **Evaluate service integration.** If an HTTP interface is needed, define its request and response contract and measure behavior under concurrent load.

These are proposed priorities. The [project roadmap](#project-roadmap) summarizes the broader work.


