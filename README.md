# ShopSearch: agentic product search with hybrid retrieval, reranking, and evaluation

ShopSearch is a product search assistant over the [WANDS](https://github.com/wayfair/WANDS) dataset: 42,994 Wayfair products, 480 real search queries, and 233,448 human relevance judgments. A shopper types a request in plain language; the system retrieves matching products, orders them, and answers with cited product IDs.

Every stage is measured against the human labels, and a CI gate fails the build if quality drops.

## Results

**Retrieval** (all 480 WANDS queries)

| System | NDCG@10 | P@10 | Recall@100 | ms/query (CPU) |
|---|---|---|---|---|
| 1. BM25 | 0.656 | 0.349 | 0.619 | 49 |
| 2. Dense (MiniLM embeddings) | 0.675 | 0.347 | 0.604 | 21 |
| 3. Hybrid (Reciprocal Rank Fusion) | 0.718 | 0.370 | 0.644 | 58 |
| 4. Hybrid + cross-encoder reranker | **0.733** | **0.388** | 0.644 | 491 |

- Hybrid retrieval plus reranking raises NDCG@10 from 0.656 (BM25) to 0.733, a 12% relative gain, using small off-the-shelf models.
- Fusing BM25 with dense search is the largest single gain and needs no extra model.
- The reranker improved 196 queries, lowered 144, and left 140 unchanged: a net gain, not a uniform one.
- Recall@100 has a ceiling of 0.915 on this dataset, because 74 queries have more than 100 `Exact` products.
- Timings are from a 2-core CPU and vary with hardware. The reranker is far faster on a GPU.

**Agent**

| Metric | Value |
|---|---|
| Routing accuracy, rule router (32-case golden set, 4 marked hard) | 84.4% |
| Citation validity (50 sampled queries) | 100% |
| Cited products labeled Exact or Partial (among judged) | 97.4% |
| End-to-end answer latency, p50 / p95 (CPU) | 491 ms / 641 ms |

These numbers come from running `ShopSearch.ipynb` without an LLM configured (rule router and template answers). `results.json` holds the numbers from the latest run.

## How it works

```mermaid
flowchart TD
    U[User message] --> R{Router}
    R -->|clarify| Q[Ask one clarifying question]
    R -->|search or filter| B[BM25 keyword search]
    R -->|search or filter| D[Dense embedding search]
    B --> F[Reciprocal Rank Fusion]
    D --> F
    F --> M[Metadata filters: rating, reviews, class]
    M --> X[Cross-encoder reranker, top 50]
    X --> A[Answer with cited product IDs]
    A --> C[Citation check: every cited ID was retrieved]
```

1. **Route.** Each message becomes one of three actions: `search`, `filter` (search plus rating or review conditions parsed from the text), or `clarify`.
2. **Retrieve.** BM25 and a bi-encoder each return a ranked list.
3. **Fuse.** Reciprocal Rank Fusion merges the lists by rank position.
4. **Filter.** Rating, review count, and product class filters are applied before reranking.
5. **Rerank.** A cross-encoder rescores the top 50 candidates.
6. **Answer and verify.** The answer cites product IDs; any answer citing a product outside the retrieved set is replaced by a deterministic template answer.

## Design decisions

| Decision | Reason |
|---|---|
| Hybrid retrieval instead of embeddings only | BM25 wins on exact names and numbers ("zachary 72.5"), dense wins on meaning ("oriental vanity"). Their errors differ, so fusion beats both. |
| RRF instead of a weighted score sum | BM25 and cosine scores are on different scales. RRF uses ranks only, needs no normalization or tuning, and so nothing was fitted to the evaluation labels. |
| Rerank 50, not all 100 | Cross-encoder cost is linear in candidates, and items ranked below 50 rarely reach the top 10. The remaining 50 keep their order, so recall is unaffected. |
| NDCG@10 as the primary metric | It accounts for result order and graded relevance (Exact vs Partial), which precision ignores. Recall@100 separately grades the retrieval stage. |
| NumPy matrix for vector search | At 43K products a brute-force dot product takes milliseconds. A vector database (Qdrant) is shown for the case where it helps: filtering inside the search. |
| Rule-based router first, LLM optional | Deterministic, free, and testable in CI. The LLM router handles phrasing the rules miss and falls back to the rules on any failure. |
| Data-driven clarification | A one-word query triggers a clarifying question only if the word is not a product type in the catalog and its top hits are spread across many product classes. |
| Price conditions are reported, not applied | WANDS has no price column. The assistant says so instead of silently ignoring the constraint. |
| Citation check on every answer | Recommending a product that was never retrieved is the most damaging failure for a shopping assistant, and it is cheap to detect exactly. |
| Module generated from the notebook | `shopsearch.py` is written from the notebook's `# export` cells, so the service and the notebook cannot drift apart. A parity check confirms it. |
| Split CI gate | Cheap deterministic checks (BM25, router) are recomputed live. Model-based metrics are gated through the committed `results.json` to avoid model downloads and a long embedding step on every CI run. |

## Repository layout

| Path | Purpose |
|---|---|
| `ShopSearch.ipynb` | The full project: explanations, code, evaluation, and the cells that generate the files below |
| `shopsearch.py` | Pipeline as an importable module (generated by the notebook) |
| `app.py` | FastAPI service |
| `eval_gate.py` | Quality gate run by CI |
| `evals/golden_set.json` | Routing test cases |
| `evals/baseline.json` | Thresholds the gate enforces |
| `results.json` | Metrics from the latest notebook run |
| `.github/workflows/eval.yml` | GitHub Actions workflow that runs the gate |
| `requirements.txt` | Dependencies |

## Running it

**Google Colab.** Upload `ShopSearch.ipynb`, choose `Runtime > Change runtime type > T4 GPU`, then `Run all`. It downloads WANDS and the models itself and takes a few minutes.

**Locally.**

```bash
git clone https://github.com/geagrawal/shopsearch-rag.git
cd shopsearch-rag
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt ipykernel
```

Open `ShopSearch.ipynb`, select the `.venv` kernel, and run all cells. On CPU the first run takes roughly 15 to 20 minutes, most of it the one-time embedding step, which is cached to `product_emb.npy`.

Add these to `.gitignore`:

```
.venv/
WANDS/
product_emb.npy
__pycache__/
.DS_Store
```

**Optional LLM.** Routing and answers work without an LLM. To use one, set these before starting the notebook or the service. Any OpenAI-compatible endpoint works.

```bash
export LLM_API_KEY=...
export LLM_MODEL=...                              # model name at your provider
export LLM_BASE_URL=https://api.openai.com/v1     # default; change for other providers
```

## API

After running the notebook once (it writes `shopsearch.py`, `app.py`, and the cached embeddings):

```bash
uvicorn app:app --port 8000
```

```bash
curl -X POST localhost:8000/chat -H "Content-Type: application/json" \
  -d '{"message": "office chair with at least 4 stars and over 100 reviews"}'

curl -X POST localhost:8000/search -H "Content-Type: application/json" \
  -d '{"query": "grey sectional sofa", "k": 5, "min_rating": 4.5}'
```

| Endpoint | Purpose |
|---|---|
| `GET /health` | Liveness check and whether an LLM is configured |
| `POST /search` | Ranked products for a query, with optional filters |
| `POST /chat` | One agent turn. Pass back `session_id` to continue a conversation, for example to answer a clarifying question |

## Evaluation gate

```bash
python eval_gate.py
```

The gate exits with an error if any metric falls more than 0.005 below `evals/baseline.json`. It recomputes BM25 metrics and router accuracy live, and checks the hybrid, reranker, and citation metrics from the committed `results.json`. GitHub Actions runs it on every push and pull request.

To accept a new baseline deliberately, delete `evals/baseline.json` and re-run the notebook.

## Known limitations

- **No price data.** Price conditions are detected and reported, not applied.
- **Incomplete labels.** Unjudged products count as irrelevant, which understates quality. Of the 17 queries that score 0 with the final system, 14 have a top 10 made entirely of unjudged products.
- **Recall@100 ceiling** of 0.915, as described under Results.
- **General-purpose models.** The embedder and reranker were not fine-tuned on this catalog.
- **Rule router gaps.** It misses implied preferences ("a dresser people love"), broad-but-wordy requests ("decor for the living room"), and product-type synonyms ("couch"). These are in the golden set as failing cases.
- **LLM path.** The LLM router and writer were exercised against a mock OpenAI-compatible server, not against a hosted provider. The reported metrics are for the rule-based path.
- **Post-retrieval filtering** can leave few candidates under strict filters. The notebook shows the in-search alternative with Qdrant.
- **Session state** in the API is in-process, which suits a single instance only.

## Next steps

- Fine-tune the embedder or reranker on WANDS labels with a held-out query split.
- Use Qdrant filtered search inside `retrieve` for strict filters.
- Cache embeddings as a CI artifact so the gate recomputes every metric live.
- Add typo tolerance and product-type weighting, the two real failure modes found in the failure analysis.
- Measure the LLM router and writer on the golden set with a hosted model.

## Data

WANDS (Wayfair ANnotation Dataset) is published by Wayfair at [github.com/wayfair/WANDS](https://github.com/wayfair/WANDS). See that repository for its license and citation.
