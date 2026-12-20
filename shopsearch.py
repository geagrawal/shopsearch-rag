"""ShopSearch pipeline. Generated from ShopSearch.ipynb (cells marked "# export"). Do not edit by hand."""

# export: imports
import re, time, json, os, urllib.request
from collections import Counter
from typing import Optional, List, Dict, Any
import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi

# export: text
def build_text(r):
    """Join the searchable columns of one product row into a single string."""
    parts = [r["product_name"], r["product_class"], r["category hierarchy"], r["product_description"]]
    return " | ".join(str(p) for p in parts if isinstance(p, str))

# export: metrics
GAIN = {"Exact": 2, "Partial": 1, "Irrelevant": 0}

def build_qrels(labels_df):
    """label table -> {query_id: {product_id: grade}}"""
    out = {}
    for qid, pid, lab in zip(labels_df.query_id, labels_df.product_id, labels_df.label):
        out.setdefault(qid, {})[pid] = GAIN[lab]
    return out

def ndcg_at_k(ranked, rel, k=10):
    dcg = sum((2 ** rel.get(p, 0) - 1) / np.log2(i + 2) for i, p in enumerate(ranked[:k]))
    ideal = sorted(rel.values(), reverse=True)[:k]
    idcg = sum((2 ** g - 1) / np.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0

def recall_at_k(ranked, rel, k=100):
    exact = {p for p, g in rel.items() if g == 2}
    if not exact:
        return None          # no Exact product exists for this query, so recall is undefined
    return len(exact & set(ranked[:k])) / len(exact)

def precision_at_k(ranked, rel, k=10):
    top = ranked[:k]
    return sum(1 for p in top if rel.get(p, 0) == 2) / k if top else 0.0

def evaluate(search_fn, name, queries_df, qrels_map):
    """Run every query through search_fn and average the metrics."""
    nd, rc, pr, t0 = [], [], [], time.time()
    for qid, q in zip(queries_df.query_id, queries_df["query"]):
        ranked = search_fn(q)
        rel = qrels_map.get(qid, {})
        nd.append(ndcg_at_k(ranked, rel, 10))
        pr.append(precision_at_k(ranked, rel, 10))
        r = recall_at_k(ranked, rel, 100)
        if r is not None:
            rc.append(r)
    row = {"system": name,
           "NDCG@10": round(float(np.mean(nd)), 4),
           "P@10": round(float(np.mean(pr)), 4),
           "Recall@100": round(float(np.mean(rc)), 4),
           "ms/query": round((time.time() - t0) / len(queries_df) * 1000, 1)}
    return row, nd

# export: bm25
def tok(s):
    """Lowercase and split into alphanumeric words."""
    return re.findall(r"[a-z0-9]+", str(s).lower())

def bm25_search(q, k=100):
    scores = bm25.get_scores(tok(q))                 # one score per product
    top = np.argpartition(-scores, k)[:k]            # the k best, unordered (faster than a full sort)
    top = top[np.argsort(-scores[top])]              # order those k
    return pids[top].tolist()

# export: dense
EMB_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

def dense_search(q, k=100):
    qv = embedder.encode([q], normalize_embeddings=True)[0]
    scores = doc_emb @ qv                            # cosine similarity against every product
    top = np.argpartition(-scores, k)[:k]
    top = top[np.argsort(-scores[top])]
    return pids[top].tolist()

# export: hybrid
def rrf(lists, k=100, c=60):
    """Reciprocal Rank Fusion of several ranked lists."""
    scores = {}
    for lst in lists:
        for rank, pid in enumerate(lst):                       # rank starts at 0, hence the +1
            scores[pid] = scores.get(pid, 0.0) + 1.0 / (c + rank + 1)
    return sorted(scores, key=scores.get, reverse=True)[:k]

def hybrid_search(q, k=100):
    return rrf([bm25_search(q, k), dense_search(q, k)], k=k)

# export: rerank
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RERANK_TOP = 50

def rerank_text(pid):
    """Short product text for the cross-encoder: name, class, first 200 characters of description."""
    r = products.iloc[pid_to_row[pid]]
    desc = r["product_description"] if isinstance(r["product_description"], str) else ""
    return f'{r["product_name"]} | {r["product_class"]} | {desc[:200]}'

def rerank(q, cands, top=RERANK_TOP):
    """Reorder the first `top` candidates by cross-encoder score; the rest keep their order."""
    head, tail = cands[:top], cands[top:]
    if not head:
        return []
    scores = reranker.predict([(q, rerank_text(p)) for p in head], batch_size=64)
    head = [p for _, p in sorted(zip(scores, head), key=lambda x: -x[0])]
    return head + tail

def rerank_search(q, k=100):
    return rerank(q, hybrid_search(q, k))

# export: filters
def passes(pid, f):
    """True if a product satisfies every filter in f."""
    i = pid_to_row[pid]
    if f.get("classes") and p_class[i] not in f["classes"]:
        return False
    if f.get("min_rating") is not None and not (p_rating[i] >= f["min_rating"]):   # NaN fails
        return False
    if f.get("min_reviews") is not None and not (p_reviews[i] >= f["min_reviews"]):
        return False
    return True

def retrieve(query, filters=None, k=5):
    """Hybrid retrieval, optional filtering, then reranking. Returns the top k product_ids."""
    filters = filters or {}
    pool = hybrid_search(query, 300 if filters else 100)
    if filters:
        pool = [p for p in pool if passes(p, filters)]
    return rerank(query, pool)[:k]

def product_card(pid):
    r = products.iloc[pid_to_row[pid]]
    desc = r["product_description"] if isinstance(r["product_description"], str) else ""
    rating = None if pd.isna(r["average_rating"]) else float(r["average_rating"])
    reviews = None if pd.isna(r["review_count"]) else int(r["review_count"])
    return {"product_id": int(pid), "name": str(r["product_name"]), "class": str(r["product_class"]),
            "rating": rating, "reviews": reviews, "description": desc[:300]}

# export: router
GENERIC = {"something", "anything", "stuff", "thing", "things", "item", "items", "product", "products",
           "gift", "gifts", "present", "presents", "idea", "ideas", "furniture", "decor", "nice", "good",
           "best", "cool", "help", "need", "want", "looking", "look", "find", "show", "get", "buy", "me",
           "i", "for", "a", "an", "the", "some", "my", "home", "house", "to", "of", "please", "can", "you"}

_NUM = r"(\d(?:\.\d)?)"
_RATING = [
    r"(?:at least|over|above|minimum of|minimum|min)\s*" + _NUM + r"\s*stars?",
    _NUM + r"\s*\+\s*stars?",
    _NUM + r"\s*stars?\s*(?:\+|and up|or more|or higher|and above|or above|or better)",
    r"rated\s*" + _NUM + r"\s*(?:stars?)?\s*(?:\+|and up|or more|or higher|and above|or above|or better)?",
]
_RATING_WORDS = r"\b(?:highly rated|top rated|best rated|well rated|highest rated)\b"
_REVIEWS = [
    r"(?:at least|over|more than|minimum of|minimum|min)\s*(\d+)\s*(?:reviews|ratings)",
    r"(\d+)\s*\+\s*(?:reviews|ratings)",
]
_REVIEW_WORDS = r"\b(?:popular|well reviewed|lots of reviews|many reviews)\b"
_PRICE = [
    r"(?:under|below|less than|over|above|around|about|up to|max(?:imum)?(?: of)?)?\s*\$\s*\d[\d,]*(?:\.\d+)?",
    r"(?:under|below|less than|around|about|up to)\s*\d[\d,]*\s*(?:dollars|bucks|usd)",
    r"\b(?:cheap|cheapest|budget|affordable|inexpensive|low price|price|priced)\b",
]
_TRAILING = {"with", "and", "that", "are", "is", "has", "have", "having", "of", "or", "which", "in", "at"}

def parse_filters(message):
    """Pull rating, review, and price conditions out of a message.
    Returns (search_text, filters, unsupported)."""
    text, filters, unsupported = " " + message.lower() + " ", {}, []
    for pat in _REVIEWS:
        m = re.search(pat, text)
        if m:
            filters["min_reviews"] = int(m.group(1))
            text = text.replace(m.group(0), " ")
            break
    if "min_reviews" not in filters and re.search(_REVIEW_WORDS, text):
        filters["min_reviews"] = 50
        text = re.sub(_REVIEW_WORDS, " ", text)
    for pat in _RATING:
        m = re.search(pat, text)
        if m and 1 <= float(m.group(1)) <= 5:
            filters["min_rating"] = float(m.group(1))
            text = text.replace(m.group(0), " ")
            break
    if "min_rating" not in filters and re.search(_RATING_WORDS, text):
        filters["min_rating"] = 4.5
        text = re.sub(_RATING_WORDS, " ", text)
    for pat in _PRICE:
        if re.search(pat, text):
            unsupported = ["price"]
            text = re.sub(pat, " ", text)
    words = re.sub(r"[^a-z0-9.'\- ]", " ", text).split()
    while words and words[-1] in _TRAILING:
        words.pop()
    return " ".join(words), filters, unsupported

def _stem(w):
    return w[:-1] if len(w) > 3 and w.endswith("s") else w

def build_class_words(classes):
    """Words that appear in product class names, e.g. {'sofa', 'ottoman', 'rug', ...}."""
    return {_stem(w) for c in set(str(c) for c in classes) for w in tok(c)}

def class_spread(q, n=20):
    """Product classes among the top-n BM25 hits: (most common classes, share held by the top class)."""
    counts = Counter(str(p_class[pid_to_row[p]]) for p in bm25_search(q, n))
    top = counts.most_common(4)
    return [c for c, _ in top], (top[0][1] / n if top else 0.0)

def rule_route(message, state=None):
    """Deterministic router. Returns action, query, filters, unsupported, question, options."""
    state = state or {}
    query, filters, unsupported = parse_filters(message)
    out = {"action": "search", "query": query, "filters": filters, "unsupported": unsupported,
           "question": "", "options": []}

    pending = state.get("pending_query")
    if pending is not None:                                  # this message answers a clarifying question
        reply = query.strip()
        match = next((c for c in state.get("options", [])
                      if reply and (reply == c.lower() or reply in c.lower() or c.lower() in reply)), None)
        if match:
            filters["classes"] = [match]
            out["query"] = pending if pending.strip() else match
        else:
            out["query"] = (pending + " " + reply).strip()
        if out["query"]:
            out["action"] = "filter" if filters else "search"
            return out

    content = [t for t in tok(out["query"]) if t not in GENERIC]
    if not content:
        out.update(action="clarify", query="", question="What kind of product are you looking for?")
        return out
    if len(content) == 1 and pending is None and _stem(content[0]) not in class_words:
        options, share = class_spread(content[0])
        if share < 0.35:
            out.update(action="clarify", query=" ".join(content), options=options,
                       question=f"'{content[0]}' matches several kinds of products. Which one do you mean?")
            return out
    out["action"] = "filter" if filters else "search"
    return out

# export: llm
def llm_config():
    key, model = os.environ.get("LLM_API_KEY"), os.environ.get("LLM_MODEL")
    if not key or not model:
        return None
    return {"key": key, "model": model,
            "base": os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/")}

def llm_chat(messages, max_tokens=400, temperature=0.0, timeout=30):
    """Call an OpenAI-compatible chat completions endpoint and return the reply text."""
    cfg = llm_config()
    if cfg is None:
        raise RuntimeError("LLM not configured")
    body = json.dumps({"model": cfg["model"], "messages": messages,
                       "max_tokens": max_tokens, "temperature": temperature}).encode()
    req = urllib.request.Request(cfg["base"] + "/chat/completions", data=body,
                                 headers={"Content-Type": "application/json",
                                          "Authorization": "Bearer " + cfg["key"]})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())["choices"][0]["message"]["content"]

ROUTER_PROMPT = """You route shopping requests for a furniture and home goods catalog.
Return only a JSON object with these keys:
"action": "search", "filter", or "clarify"
"query": the product search text with any rating, review, or price conditions removed
"min_rating": a number from 1 to 5, or null
"min_reviews": an integer, or null
"question": a short clarifying question, only when action is "clarify"
Use "clarify" only when the request names no recognizable product type.
Use "filter" when the user wants a minimum rating or a minimum number of reviews.
The catalog has no price data, so never turn a price into a filter."""

def llm_route(message, state=None):
    """LLM router with validation. Falls back to rule_route on any failure."""
    state = state or {}
    base = rule_route(message, state)
    if state.get("pending_query") is not None and base["filters"].get("classes"):
        return base                                          # the reply picked an offered option
    try:
        user = message
        if state.get("pending_query") is not None:
            user = f"Earlier request: {state['pending_query']}\nThe user was asked to clarify and replied: {message}"
        raw = llm_chat([{"role": "system", "content": ROUTER_PROMPT},
                        {"role": "user", "content": user}], max_tokens=200)
        obj = json.loads(re.search(r"\{.*\}", raw, re.S).group(0))
        action = obj.get("action")
        if action not in ("search", "filter", "clarify"):
            return base
        filters = dict(base["filters"])
        mr, mv = obj.get("min_rating"), obj.get("min_reviews")
        if isinstance(mr, (int, float)) and not isinstance(mr, bool) and 1 <= mr <= 5:
            filters.setdefault("min_rating", float(mr))
        if isinstance(mv, (int, float)) and not isinstance(mv, bool) and mv >= 1:
            filters.setdefault("min_reviews", int(mv))
        query = str(obj.get("query") or base["query"]).strip()
        if action == "clarify" and state.get("pending_query") is not None:
            action = "search"                                # one clarifying question at most
        if action == "clarify":
            pending_text = " ".join(t for t in tok(base["query"]) if t not in GENERIC)
            return {"action": "clarify", "query": pending_text, "filters": {}, "unsupported": base["unsupported"],
                    "question": str(obj.get("question") or base["question"] or "What kind of product are you looking for?"),
                    "options": base["options"]}
        return {"action": "filter" if filters else "search", "query": query, "filters": filters,
                "unsupported": base["unsupported"], "question": "", "options": []}
    except Exception:
        return base

def route(message, state=None):
    return llm_route(message, state) if llm_config() else rule_route(message, state)

# export: answer
ANSWER_PROMPT = """You are a shopping assistant for a furniture and home goods store.
Answer the request using only the products listed. Recommend up to three.
Cite every product you mention with its id in square brackets, like [123].
Never mention a product that is not listed. Keep the answer under 120 words."""

def build_context(found):
    lines = []
    for pid in found:
        c = product_card(pid)
        lines.append(f"[{c['product_id']}] {c['name']} | {c['class']} | "
                     f"{c['rating']} stars, {c['reviews']} reviews | {c['description']}")
    return "\n".join(lines)

def describe_filters(filters):
    parts = []
    if filters.get("classes"):
        parts.append("class: " + ", ".join(filters["classes"]))
    if filters.get("min_rating") is not None:
        parts.append(f"rating >= {filters['min_rating']}")
    if filters.get("min_reviews") is not None:
        parts.append(f"reviews >= {filters['min_reviews']}")
    return "; ".join(parts)

PRICE_NOTE = "Note: this catalog has no price data, so the price condition was not applied."

def template_answer(query, found, filters=None, unsupported=None):
    filters, unsupported = filters or {}, unsupported or []
    note = ("\n" + PRICE_NOTE) if "price" in unsupported else ""
    cond = f" ({describe_filters(filters)})" if filters else ""
    if not found:
        return f"No products matched '{query}'{cond}. Try relaxing the conditions." + note
    lines = [f"Top matches for '{query}'{cond}:"]
    for i, pid in enumerate(found, 1):
        c = product_card(pid)
        stars = f"{c['rating']} stars from {c['reviews']} reviews" if c["rating"] is not None else "no ratings yet"
        lines.append(f"{i}. {c['name']} [{c['product_id']}] ({c['class']}, {stars})")
    return "\n".join(lines) + note

def check_citations(answer, found):
    """Returns (cited ids, grounded). Grounded = cites something, and only retrieved products."""
    cited = {int(x) for x in re.findall(r"\[(\d+)\]", answer)}
    return sorted(cited), bool(cited) and cited <= set(int(p) for p in found)

def generate_answer(query, found, filters=None, unsupported=None):
    """Returns (answer, cited ids, grounded, writer)."""
    unsupported = unsupported or []
    if found and llm_config():
        try:
            user = f"Request: {query}\n"
            if filters:
                user += f"Applied filters: {describe_filters(filters)}\n"
            if "price" in unsupported:
                user += "The user gave a price condition. Say that price data is not available.\n"
            user += "Products:\n" + build_context(found)
            text = llm_chat([{"role": "system", "content": ANSWER_PROMPT}, {"role": "user", "content": user}])
            cited, grounded = check_citations(text, found)
            if grounded:
                return text, cited, True, "llm"
        except Exception:
            pass
    text = template_answer(query, found, filters, unsupported)
    cited, grounded = check_citations(text, found)
    return text, cited, grounded, "template"

# export: agent
class ShopAgent:
    def __init__(self, k=5):
        self.k = k

    def chat(self, message, state=None):
        t0 = time.perf_counter()
        decision = route(message, state)
        t1 = time.perf_counter()
        if decision["action"] == "clarify":
            return {"action": "clarify", "answer": decision["question"], "options": decision["options"],
                    "query": decision["query"], "filters": {}, "unsupported": decision["unsupported"],
                    "products": [], "cited": [], "grounded": None, "writer": None,
                    "state": {"pending_query": decision["query"], "options": decision["options"]},
                    "trace": {"route_ms": round((t1 - t0) * 1000, 1)}}
        found = retrieve(decision["query"], decision["filters"], self.k)
        t2 = time.perf_counter()
        answer, cited, grounded, writer = generate_answer(decision["query"], found,
                                                          decision["filters"], decision["unsupported"])
        t3 = time.perf_counter()
        return {"action": decision["action"] if found else "no_results", "answer": answer, "options": [],
                "query": decision["query"], "filters": decision["filters"], "unsupported": decision["unsupported"],
                "products": [product_card(p) for p in found], "cited": cited, "grounded": grounded, "writer": writer,
                "state": {},
                "trace": {"route_ms": round((t1 - t0) * 1000, 1), "retrieve_ms": round((t2 - t1) * 1000, 1),
                          "answer_ms": round((t3 - t2) * 1000, 1), "total_ms": round((t3 - t0) * 1000, 1)}}

# export: router_eval
def score_router(cases, route_fn):
    """Returns (accuracy, list of failed cases)."""
    failures = []
    for c in cases:
        d = route_fn(c["message"], None)
        got = {"action": d["action"],
               "filters": {k: v for k, v in d["filters"].items() if k != "classes"},
               "unsupported": d["unsupported"]}
        want = {"action": c["action"], "filters": c.get("filters", {}), "unsupported": c.get("unsupported", [])}
        if got != want:
            failures.append({"message": c["message"], "want": want, "got": got, "hard": c.get("hard", False)})
    return 1 - len(failures) / len(cases), failures

# export: init
def init_pipeline(data_dir="WANDS/dataset", with_models=True, emb_file="product_emb.npy", device=None):
    """Load data and indexes into module globals. with_models=False skips the embedder and reranker."""
    global products, queries, labels, pids, pid_to_row, p_class, p_rating, p_reviews
    global qrels, bm25, class_words, embedder, doc_emb, reranker
    products = pd.read_csv(f"{data_dir}/product.csv", sep="\t")
    queries = pd.read_csv(f"{data_dir}/query.csv", sep="\t")
    labels = pd.read_csv(f"{data_dir}/label.csv", sep="\t")
    products["text"] = products.apply(build_text, axis=1)
    pids = products.product_id.to_numpy()
    pid_to_row = {p: i for i, p in enumerate(pids)}
    p_class = products.product_class.to_numpy()
    p_rating = products.average_rating.to_numpy(dtype=float)
    p_reviews = products.review_count.to_numpy(dtype=float)
    qrels = build_qrels(labels)
    bm25 = BM25Okapi([tok(t) for t in products.text])
    class_words = build_class_words(p_class)
    embedder = doc_emb = reranker = None
    if with_models:
        import torch
        from sentence_transformers import SentenceTransformer, CrossEncoder
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        embedder = SentenceTransformer(EMB_MODEL, device=device)
        embedder.max_seq_length = 128
        if os.path.exists(emb_file):
            doc_emb = np.load(emb_file)
        else:
            doc_emb = embedder.encode(products.text.tolist(), batch_size=128, normalize_embeddings=True)
            np.save(emb_file, doc_emb)
        reranker = CrossEncoder(RERANK_MODEL, device=device, max_length=256)
