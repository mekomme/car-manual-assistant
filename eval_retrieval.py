"""Retrieval eval: do the right manual pages land in the top 8 for a fixed set of Hebrew problems?

    python eval_retrieval.py path/to/manual.pdf [eval_cases.json]

Each case has a Hebrew problem and a regex for the text of the pages that really cover it, so "relevant" is decided
by the manual itself, not by hand-picked page numbers. Retrieval runs offline. Gemini is only used for the English
keywords, and they are cached in .eval_keywords.json, so reruns are free. Prints chunk pages and ranks, never manual text.
"""
import json
import os
import re
import sys
from pathlib import Path

import rag

CACHE = Path(__file__).parent / ".eval_keywords.json"


def evaluate(pages: list[tuple[int, str]], cases: list[dict], keywords_for) -> list[dict]:
    """For each case: its keywords, the 1-based rank of the first relevant hit (None if not in the top k), the
    relevant pages found, and how many pages in the manual are relevant at all."""
    chunks = rag.chunk_pages(pages)
    index = rag.build_index(chunks)
    rows = []
    for case in cases:
        relevant = {page for page, text in pages if re.search(case["pattern"], " ".join(text.split()), re.I)}
        keywords = keywords_for(case["problem"])
        hits = rag.search(index, chunks, rag.search_query(case["problem"], keywords))
        ranks = [n for n, hit in enumerate(hits, start=1) if hit["page"] in relevant]
        rows.append({"problem": case["problem"], "keywords": keywords, "rank": ranks[0] if ranks else None,
                     "found": sorted({hits[n - 1]["page"] for n in ranks}), "relevant": len(relevant)})
    return rows


def main(pdf_path: str, cases_path: str = "eval_cases.json") -> int:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).parent / ".env")
    cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}

    def keywords_for(problem: str) -> str:
        if problem not in cache:
            cache[problem], _ = rag.keywords_or_question(os.environ["GEMINI_API_KEY"], problem, allow_question=False)
            CACHE.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
        return cache[problem]

    pages = rag.extract_pages(Path(pdf_path).read_bytes())
    rows = evaluate(pages, json.loads(Path(cases_path).read_text(encoding="utf-8")), keywords_for)
    for row in rows:
        status = "PASS" if row["rank"] else "FAIL" if row["relevant"] else "N/A "
        print(f"{status} rank={row['rank'] or '-':<2} found={row['found']} | {row['keywords']} | {row['problem']}")
    scored = [row for row in rows if row["relevant"]]  # cases this manual covers at all
    hit = sum(1 for row in scored if row["rank"])
    mrr = sum(1 / row["rank"] for row in scored if row["rank"]) / max(len(scored), 1)
    print(f"\nhit@{rag.TOP_K}: {hit}/{len(scored)}   MRR: {mrr:.2f}   (N/A: the manual has no page matching the pattern)")
    return 0 if hit == len(scored) else 1


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    sys.exit(main(*sys.argv[1:3]))
