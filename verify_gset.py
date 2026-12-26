#!/usr/bin/env python3
"""Independent Zero-Float Exact Integer Verifier for Official Stanford Gset Max-Cut & Ising Spin-Glass.

Computes exact arbitrary-precision integer Cut(s) = sum_{(u,v,w) in E, s[u] != s[v]} w
directly from the raw Stanford Gset graph file, rejecting any length mismatch,
invalid spin value (must be strictly int +1 or -1), non-finite entry, or cut drift.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple


@dataclass
class GsetGraph:
    name: str
    path: str
    n_nodes: int
    n_edges: int
    edges: List[Tuple[int, int, int]]  # 0-indexed (u, v, w)


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_gset(path: str | Path) -> GsetGraph:
    p = Path(path)
    lines = [ln.strip() for ln in p.read_text(encoding="latin-1").splitlines() if ln.strip()]
    if not lines:
        raise ValueError(f"Empty Gset file: {p}")
    n_hdr, m_hdr = map(int, lines[0].split()[:2])
    edges: List[Tuple[int, int, int]] = []
    for ln in lines[1:]:
        parts = ln.split()
        if len(parts) < 3:
            continue
        u, v, w = int(parts[0]), int(parts[1]), int(parts[2])
        if not (1 <= u <= n_hdr and 1 <= v <= n_hdr and u != v):
            raise ValueError(f"Invalid edge ({u}, {v}) in {p} for n={n_hdr}")
        edges.append((u - 1, v - 1, w))
    if len(edges) != m_hdr:
        raise ValueError(f"Edge count mismatch in {p}: header={m_hdr}, parsed={len(edges)}")
    return GsetGraph(name=p.name, path=str(p), n_nodes=n_hdr, n_edges=m_hdr, edges=edges)


def decode_spin_string(spin_str: str) -> List[int]:
    """Decode compact '+' / '-' string (or '1' / '0' bitstring) into strict +1/-1 list."""
    out: List[int] = []
    for ch in spin_str.strip():
        if ch == "+" or ch == "1":
            out.append(1)
        elif ch == "-" or ch == "0":
            out.append(-1)
        else:
            raise ValueError(f"Invalid spin character: {ch!r}")
    return out


def encode_spin_string(spins: Sequence[int]) -> str:
    chars = []
    for s in spins:
        if s == 1:
            chars.append("+")
        elif s == -1:
            chars.append("-")
        else:
            raise ValueError(f"Invalid spin value: {s!r}")
    return "".join(chars)


def verify_maxcut_solution(
    graph: GsetGraph,
    spins: Sequence[int],
    claimed_cut: Optional[int] = None,
) -> Dict[str, object]:
    """Strictly verify spin vector s in {-1, +1}^n and compute exact integer cut weight."""
    if len(spins) != graph.n_nodes:
        return {"ok": False, "reason": f"Length mismatch: got {len(spins)}, expected {graph.n_nodes}"}

    # Strict type & domain validation (no bool tricks, no floats, no 0/2!)
    s_clean: List[int] = []
    for idx, val in enumerate(spins):
        if isinstance(val, bool) or not isinstance(val, int) or val not in (-1, 1):
            return {"ok": False, "reason": f"Invalid spin at index {idx}: {val!r} (must be int -1 or +1)"}
        s_clean.append(val)

    exact_cut = 0
    cut_edges = 0
    for u, v, w in graph.edges:
        if s_clean[u] != s_clean[v]:
            exact_cut += w
            cut_edges += 1

    if claimed_cut is not None:
        if isinstance(claimed_cut, bool) or not isinstance(claimed_cut, int):
            return {"ok": False, "reason": f"Non-integer claimed_cut: {claimed_cut!r}"}
        if exact_cut != claimed_cut:
            return {
                "ok": False,
                "reason": f"Cut drift: exact={exact_cut} vs claimed={claimed_cut}",
                "exact_cut": exact_cut,
            }

    return {
        "ok": True,
        "exact_cut": exact_cut,
        "cut_edges": cut_edges,
        "n_plus": sum(1 for v in s_clean if v == 1),
        "n_minus": sum(1 for v in s_clean if v == -1),
    }
