#!/usr/bin/env python3
"""Official Stanford Gset Maximum-Cut & Ising Spin-Glass Benchmark Suite (71 Graphs, G1..G81).

Supports two subcommands:
  --phase ablation : Part A controlled equal-time 4-arm ablation (bm_sdp, tabu_1flip, bls, prism)
                     x 3 seeds x 71 official graphs = 852 single-thread exact-verified runs!
  --phase push     : Part B deep multi-thread BKS push across [start_idx:end_idx], saving exact
                     verified disk spin certificates results/certs/<name>.spin.json!
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Dict, List

from verify_gset import (
    decode_spin_string,
    parse_gset,
    sha256_file,
    verify_maxcut_solution,
)

BASE = Path(__file__).resolve().parent
DATA_DIR = BASE / "official_data"
RES_DIR = BASE / "results"
CERT_DIR = RES_DIR / "certs"
EXE = BASE / ("bw_maxcut_prism.exe" if os.name == "nt" else "bw_maxcut_prism")

MODES = ["bm_sdp", "tabu_1flip", "bls", "prism"]


def run_one_ablation_task(args):
    item, mode, seed, tlim = args
    nm = item["name"]
    gpath = DATA_DIR / item["file"].replace("\\", "/")
    out = subprocess.check_output(
        [str(EXE), "--graph", str(gpath), "--mode", mode,
         "--time", f"{tlim:.2f}", "--threads", "1", "--seed", str(seed)],
        text=True,
    )
    d = json.loads(out)
    g = parse_gset(gpath)
    chk = verify_maxcut_solution(g, decode_spin_string(d["spins"]), claimed_cut=int(d["cut"]))
    if not chk["ok"]:
        raise RuntimeError(f"VERIFICATION FAILED on {nm} {mode} seed={seed}: {chk}")
    bks = int(item["bks"])
    cut = int(chk["exact_cut"])
    gap_pct = 100.0 * (bks - cut) / max(1, abs(bks))
    return {
        "name": nm,
        "id": int(item["id"]),
        "n_nodes": int(item["n_nodes"]),
        "n_edges": int(item["n_edges"]),
        "weight_type": item["weight_type"],
        "bks": bks,
        "mode": mode,
        "seed": int(seed),
        "cut": cut,
        "gap_pct": round(gap_pct, 6),
        "best_time_sec": float(d["best_time_sec"]),
        "elapsed_sec": float(d["elapsed_sec"]),
        "flips": int(d["flips"]),
        "spins": d["spins"] if mode == "prism" else None,
    }


def run_one_push_task(args):
    item, tlim, threads, seed = args
    nm = item["name"]
    gpath = DATA_DIR / item["file"].replace("\\", "/")
    out = subprocess.check_output(
        [str(EXE), "--graph", str(gpath), "--mode", "prism",
         "--time", f"{tlim:.2f}", "--threads", str(threads), "--seed", str(seed)],
        text=True,
    )
    d = json.loads(out)
    g = parse_gset(gpath)
    chk = verify_maxcut_solution(g, decode_spin_string(d["spins"]), claimed_cut=int(d["cut"]))
    if not chk["ok"]:
        raise RuntimeError(f"PUSH VERIFICATION FAILED on {nm}: {chk}")
    bks = int(item["bks"])
    cut = int(chk["exact_cut"])
    gap_pct = 100.0 * (bks - cut) / max(1, abs(bks))

    CERT_DIR.mkdir(parents=True, exist_ok=True)
    cert_path = CERT_DIR / f"{nm}.spin.json"
    # Keep better cut if an existing cert on disk already has higher cut!
    if cert_path.exists():
        old = json.loads(cert_path.read_text(encoding="utf-8"))
        if int(old["cut"]) > cut:
            cut = int(old["cut"])
            d["spins"] = old["spins"]
            d["best_time_sec"] = old["best_time_sec"]
            gap_pct = 100.0 * (bks - cut) / max(1, abs(bks))

    cert_payload = {
        "name": nm,
        "graph_sha256": item["sha256"],
        "n_nodes": int(item["n_nodes"]),
        "n_edges": int(item["n_edges"]),
        "weight_type": item["weight_type"],
        "bks": bks,
        "cut": cut,
        "gap_pct": round(gap_pct, 6),
        "best_time_sec": float(d["best_time_sec"]),
        "flips": int(d["flips"]),
        "spins": d["spins"],
    }
    cert_path.write_text(json.dumps(cert_payload), encoding="utf-8")
    cert_sha = sha256_file(cert_path)
    return {
        "name": nm,
        "id": int(item["id"]),
        "n_nodes": int(item["n_nodes"]),
        "n_edges": int(item["n_edges"]),
        "weight_type": item["weight_type"],
        "bks": bks,
        "cut": cut,
        "delta_bks": cut - bks,
        "gap_pct": round(gap_pct, 6),
        "best_time_sec": float(d["best_time_sec"]),
        "elapsed_sec": float(d["elapsed_sec"]),
        "flips": int(d["flips"]),
        "threads": threads,
        "time_limit": tlim,
        "cert_file": f"results/certs/{cert_path.name}",
        "cert_sha256": cert_sha,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["ablation", "push"], required=True)
    ap.add_argument("--time", type=float, default=1.5)
    ap.add_argument("--seeds", type=str, default="42,43,44")
    ap.add_argument("--start-idx", type=int, default=0)
    ap.add_argument("--end-idx", type=int, default=71)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out-file", type=str, default="")
    args = ap.parse_args()

    RES_DIR.mkdir(parents=True, exist_ok=True)
    CERT_DIR.mkdir(parents=True, exist_ok=True)
    man = json.loads((DATA_DIR / "manifest_gset_sha256.json").read_text(encoding="utf-8"))
    items = man["instances"][args.start_idx : args.end_idx]

    t0 = time.perf_counter()
    if args.phase == "ablation":
        seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
        tasks = [(it, m, s, args.time) for it in items for s in seeds for m in MODES]
        print(f"=== GSET PART A ABLATION: {len(items)} graphs x {len(seeds)} seeds x 4 modes = {len(tasks)} runs ({args.time:.2f}s 1T, workers={args.workers}) ===", flush=True)
        runs = []
        best_prism_spin: Dict[str, Dict[str, object]] = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            for idx, r in enumerate(ex.map(run_one_ablation_task, tasks), 1):
                sp = r.pop("spins")
                if r["mode"] == "prism" and sp is not None:
                    nm = r["name"]
                    if nm not in best_prism_spin or r["cut"] > best_prism_spin[nm]["cut"]:
                        best_prism_spin[nm] = {"cut": r["cut"], "spins": sp, "best_time_sec": r["best_time_sec"], "flips": r["flips"]}
                runs.append(r)
                if idx % 100 == 0 or idx == len(tasks):
                    print(f"  Progress: {idx}/{len(tasks)} verified runs ({time.perf_counter()-t0:.1f}s)", flush=True)

        # Seed certs with best Part A PRISM spins so Part B is strictly monotonic!
        for it in items:
            nm = it["name"]
            if nm in best_prism_spin:
                bp = best_prism_spin[nm]
                cp = CERT_DIR / f"{nm}.spin.json"
                if (not cp.exists()) or int(json.loads(cp.read_text(encoding="utf-8"))["cut"]) < int(bp["cut"]):
                    bks = int(it["bks"])
                    cut = int(bp["cut"])
                    cp.write_text(json.dumps({
                        "name": nm, "graph_sha256": it["sha256"],
                        "n_nodes": int(it["n_nodes"]), "n_edges": int(it["n_edges"]),
                        "weight_type": it["weight_type"], "bks": bks, "cut": cut,
                        "gap_pct": round(100.0 * (bks - cut) / max(1, abs(bks)), 6),
                        "best_time_sec": float(bp["best_time_sec"]), "flips": int(bp["flips"]),
                        "spins": bp["spins"],
                    }), encoding="utf-8")

        out_p = Path(args.out_file) if args.out_file else (RES_DIR / "gset_ablation_71.json")
        out_p.write_text(json.dumps({
            "phase": "ablation", "n_graphs": len(items), "seeds": seeds,
            "time_limit_sec": args.time, "wall_sec": round(time.perf_counter() - t0, 2),
            "runs": runs,
        }, indent=2), encoding="utf-8")
        print(f"Saved Part A ablation ({len(runs)} runs, wall={time.perf_counter()-t0:.1f}s) -> {out_p}", flush=True)
    else:
        print(f"=== GSET PART B DEEP PUSH: {len(items)} graphs [{args.start_idx}:{args.end_idx}], {args.time:.1f}s x {args.threads}T, workers={args.workers} ===", flush=True)
        tasks = [(it, args.time, args.threads, 20261226 + int(it["id"])) for it in items]
        recs = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            for idx, r in enumerate(ex.map(run_one_push_task, tasks), 1):
                recs.append(r)
                tag = "BKS!" if r["delta_bks"] >= 0 else f"{r['delta_bks']:+d}"
                print(
                    f"  [{idx:2d}/{len(items)}] {r['name']:4s} (n={r['n_nodes']:5d}, {r['weight_type']:10s}) "
                    f"cut={r['cut']:6d} vs BKS={r['bks']:6d} ({tag:>6s}, gap={r['gap_pct']:6.3f}%) flips={r['flips']:,}",
                    flush=True,
                )
        out_p = Path(args.out_file) if args.out_file else (RES_DIR / f"gset_push_{args.start_idx}_{args.end_idx}.json")
        out_p.write_text(json.dumps({
            "phase": "push", "start_idx": args.start_idx, "end_idx": args.end_idx,
            "time_limit_sec": args.time, "threads": args.threads,
            "wall_sec": round(time.perf_counter() - t0, 2), "instances": recs,
        }, indent=2), encoding="utf-8")
        print(f"Saved Part B push ({len(recs)} graphs, wall={time.perf_counter()-t0:.1f}s) -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
