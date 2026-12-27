"""Local layout screening experiment. Run independently of the cloud pipeline."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pymupdf as fitz


def column_features(gray):
    dark = gray < 196
    active = dark.sum(axis=1) >= 4
    # Close single-row holes in thin glyphs.
    active[1:-1] |= active[:-2] & active[2:]
    edges = np.flatnonzero(np.diff(np.r_[False, active, False])).reshape(-1, 2)
    width = gray.shape[1]
    short = leaders = rows = 0
    for a, b in edges:
        if not 3 <= b-a <= 15:
            continue
        ink = dark[a:b].any(axis=0)
        xs = np.flatnonzero(ink)
        if xs.size < 15:
            continue
        rows += 1
        # Narrow trailing island after white space (page number after a title).
        gaps = np.flatnonzero(np.diff(xs) >= 6)
        if gaps.size:
            last = xs[gaps[-1]+1]
            if 2 <= xs[-1]-last <= 21 and last-xs[0] >= 16 and xs.size < width*.64:
                short += 1
        # Detect long runs with no tall glyphs, bounded by text on both ends.
        tall = np.flatnonzero((gray[a:b] < 210).sum(axis=0) >= 3)
        if tall.size >= 10:
            for k in np.flatnonzero(np.diff(tall) >= 25):
                if k >= 6 and 1 <= tall[-1]-tall[k+1] <= 22:
                    leaders += 1
                    break
    return rows, short, leaders


def measure(page):
    scale = 480 / page.rect.width
    pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), colorspace=fitz.csGRAY, alpha=False)
    gray = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
    pad = int(.05 * pix.height)
    gray = gray[pad:pix.height-pad, 10:-10]
    mid = gray.shape[1] // 2
    narrow = sum((np.array(column_features(g)) for g in (gray[:, :mid], gray[:, mid:])))
    wide = column_features(gray)
    def score(v):
        rows, short, leaders = map(int, v)
        hits = short + leaders
        return dict(rows=rows, short=short, leaders=leaders,
                    score=round(hits * min(1, hits / max(1, rows*.65)), 2))
    return max(map(score, [narrow, wide]), key=lambda x: x["score"])


def scan(path):
    with fitz.open(path) as doc:
        return [dict(page=p.number+1, **measure(p)) for p in doc]


def candidates(pages, threshold=40):
    """Group nearby peaks, retain singletons, include one page of context."""
    peaks = [r["page"] for r in pages if r["score"] >= threshold]
    groups = []
    for n in peaks:
        if groups and n - groups[-1][-1] <= 2:
            groups[-1].append(n)
        else:
            groups.append([n])
    return {
        "priority_ranges": [[max(1, g[0]-1), min(len(pages), g[-1]+1)]
                            for g in groups if len(g) >= 2],
        "isolated_pages": [g[0] for g in groups if len(g) == 1],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--threshold", type=float, default=40)
    args = parser.parse_args()
    if args.output.suffix.lower() != ".json":
        parser.error("output must be a .json file")
    start = time.perf_counter()
    pages = scan(args.pdf)
    result = candidates(pages, args.threshold)
    result.update(seconds=round(time.perf_counter()-start, 2),
                  total_pages=len(pages), threshold=args.threshold)
    print(result)
    args.output.write_text(json.dumps(dict(**result, pages=pages), indent=2), encoding="utf-8")
