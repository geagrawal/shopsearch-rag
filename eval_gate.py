"""Quality gate. Exits 1 if any metric falls more than TOL below evals/baseline.json."""
import json
import sys

import shopsearch as ss

TOL = 0.005


def main():
    baseline = json.load(open("evals/baseline.json"))
    committed = json.load(open("results.json"))
    checks = []   # (name, current value, baseline value)

    # 1. BM25, recomputed live
    ss.init_pipeline(with_models=False)
    row, _ = ss.evaluate(ss.bm25_search, "1. BM25", ss.queries, ss.qrels)
    for metric in ("NDCG@10", "Recall@100"):
        checks.append((f"live BM25 {metric}", row[metric], baseline["retrieval"]["1. BM25"][metric]))

    # 2. Model-based systems, from the committed results file
    by_name = {r["system"]: r for r in committed["retrieval"]}
    for name, want in baseline["retrieval"].items():
        for metric, value in want.items():
            got = by_name.get(name, {}).get(metric)
            checks.append((f"committed {name} {metric}", got, value))

    # 3. Router, recomputed live on the golden set
    cases = json.load(open("evals/golden_set.json"))
    acc, _ = ss.score_router(cases, ss.rule_route)
    checks.append(("live router accuracy", round(acc, 4), baseline["router_accuracy_rules"]))

    # 4. Answer grounding, from the committed results file
    checks.append(("committed citation validity", committed["agent"]["citation_validity"], baseline["citation_validity"]))

    failed = False
    for name, got, want in checks:
        ok = got is not None and got >= want - TOL
        failed = failed or not ok
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {got} (baseline {want})")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
