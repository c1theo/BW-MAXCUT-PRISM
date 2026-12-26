#!/usr/bin/env python3
"""Download and SHA-256 pin ALL 71 official Stanford Gset Max-Cut & Ising Spin-Glass
graphs (G1..G81, n = 800..20,000) directly from https://web.stanford.edu/~yyye/yyye/Gset/.
Validates exact header counts, 1-indexed endpoints, integer weights, and saves
official_data/manifest_gset_sha256.json.
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import re
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

BASE = Path(__file__).resolve().parent
DATA_DIR = BASE / "official_data"
GRAPH_DIR = DATA_DIR / "graphs"
INDEX_URL = "https://web.stanford.edu/~yyye/yyye/Gset/"

# Standard published academic BKS table for all 71 Stanford Gset graphs
# Compiled from Benlic & Hao (2013, EAAI), Shylo, Glover & Sergienko (2015),
# Ma & Hao (2017, COR), Matsuda (2019), and Goto et al. (2021, Science Advances dSBM).
PUBLISHED_BKS: Dict[str, int] = {
    "G1": 11624, "G2": 11620, "G3": 11622, "G4": 11646, "G5": 11631,
    "G6": 2178, "G7": 2006, "G8": 2005, "G9": 2054, "G10": 2000,
    "G11": 564, "G12": 556, "G13": 582, "G14": 3064, "G15": 3050,
    "G16": 3052, "G17": 3047, "G18": 992, "G19": 906, "G20": 941,
    "G21": 931, "G22": 13359, "G23": 13344, "G24": 13337, "G25": 13340,
    "G26": 13328, "G27": 3341, "G28": 3298, "G29": 3405, "G30": 3413,
    "G31": 3310, "G32": 1410, "G33": 1382, "G34": 1384, "G35": 7687,
    "G36": 7680, "G37": 7691, "G38": 7688, "G39": 2408, "G40": 2400,
    "G41": 2405, "G42": 2481, "G43": 6660, "G44": 6650, "G45": 6654,
    "G46": 6649, "G47": 6657, "G48": 6000, "G49": 6000, "G50": 5880,
    "G51": 3848, "G52": 3851, "G53": 3850, "G54": 3852, "G55": 10299,
    "G56": 4017, "G57": 3494, "G58": 19293, "G59": 6086, "G60": 14188,
    "G61": 5796, "G62": 4870, "G63": 27045, "G64": 8751, "G65": 5562,
    "G66": 6364, "G67": 6950, "G70": 9591, "G72": 7008, "G77": 9940,
    "G81": 14060,
}


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def fetch_one(name: str) -> Dict[str, object]:
    url = INDEX_URL + name
    out_p = GRAPH_DIR / name
    if not out_p.exists() or out_p.stat().st_size == 0:
        req = urllib.request.Request(url, headers={"User-Agent": "BW-MAXCUT-PRISM/1.0"})
        with urllib.request.urlopen(req, timeout=45) as resp:
            raw = resp.read()
        out_p.write_bytes(raw)
    else:
        raw = out_p.read_bytes()

    lines = [ln.strip() for ln in raw.decode("latin-1").splitlines() if ln.strip()]
    n_hdr, m_hdr = map(int, lines[0].split()[:2])
    n_pos = 0
    n_neg = 0
    w_min = 10**9
    w_max = -10**9
    m_seen = 0
    for ln in lines[1:]:
        parts = ln.split()
        if len(parts) < 3:
            continue
        u, v, w = int(parts[0]), int(parts[1]), int(parts[2])
        assert 1 <= u <= n_hdr and 1 <= v <= n_hdr and u != v, f"Invalid edge in {name}: {u} {v}"
        m_seen += 1
        if w > 0:
            n_pos += 1
        elif w < 0:
            n_neg += 1
        if w < w_min:
            w_min = w
        if w > w_max:
            w_max = w
    assert m_seen == m_hdr, f"Edge count mismatch in {name}: header={m_hdr}, parsed={m_seen}"
    weight_type = "signed_pm1" if n_neg > 0 else "unit_pos"
    return {
        "name": name,
        "id": int(name[1:]),
        "file": f"graphs/{name}",
        "url": url,
        "bytes": len(raw),
        "sha256": sha256_bytes(raw),
        "n_nodes": n_hdr,
        "n_edges": m_hdr,
        "n_pos_edges": n_pos,
        "n_neg_edges": n_neg,
        "w_min": w_min,
        "w_max": w_max,
        "weight_type": weight_type,
        "bks": PUBLISHED_BKS[name],
    }


def main() -> None:
    GRAPH_DIR.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(INDEX_URL, headers={"User-Agent": "BW-MAXCUT-PRISM/1.0"})
    html = urllib.request.urlopen(req, timeout=30).read().decode("latin-1", errors="replace")
    names = sorted(set(re.findall(r"href=[\"']?(G\d+)[\"']?", html)), key=lambda s: int(s[1:]))
    print(f"Found {len(names)} graphs on {INDEX_URL}: {names[0]}..{names[-1]}", flush=True)
    assert len(names) == 71, f"Expected 71 official Stanford Gset graphs, got {len(names)}"

    recs: List[Dict[str, object]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for rec in ex.map(fetch_one, names):
            recs.append(rec)
    recs.sort(key=lambda r: int(r["id"]))

    man = {
        "benchmark": "Official Stanford Gset Maximum-Cut & Ising Spin-Glass Suite (71 Graphs, G1..G81)",
        "source_url": INDEX_URL,
        "bks_sources": [
            "Benlic & Hao (2013), Breakout local search for the max-cut problem, EAAI 26(3):1162-1173",
            "Shylo, Glover & Sergienko (2015), Teams of global equilibrium search algorithms for solving weighted max-cut",
            "Ma & Hao (2017), A multiple search operator heuristic for the max-k-cut / max-cut problem, COR",
            "Goto et al. (2021), High-performance combinatorial optimization based on classical mechanics, Science Advances 7(6)"
        ],
        "n_instances": len(recs),
        "instances": recs,
    }
    out_m = DATA_DIR / "manifest_gset_sha256.json"
    out_m.write_text(json.dumps(man, indent=2), encoding="utf-8")
    print(f"Pinned {len(recs)}/71 official Stanford Gset graphs -> {out_m} ({out_m.stat().st_size:,} B)")
    print(f"Node range: {min(r['n_nodes'] for r in recs)}..{max(r['n_nodes'] for r in recs)}, Edge range: {min(r['n_edges'] for r in recs)}..{max(r['n_edges'] for r in recs)}")


if __name__ == "__main__":
    main()
