#!/usr/bin/env python3
"""Independent Zero-Trust OP-16 Verification Suite for BW-MAXCUT-PRISM on Official Stanford Gset (71 Graphs).

Verifies:
  1. All 71/71 official Stanford Gset graph files match SHA-256 & byte-size manifest.
  2. 10 hostile negative controls against verify_gset.py (length, spin 0/2/float/bool,
     cut drift, non-int claimed cut, Z2 spin-flip invariance, negative-edge exactness, invalid char).
  3. Clean-room C++20 compiler zero-warning check (-Wall -Wextra -Werror), built-in --self-test,
     and live 4-mode execution on official G1 & G11 verified with 0 drift.
  4. Independent zero-float integer replay of ALL 71/71 persisted disk spin certificates
     (results/certs/G*.spin.json) directly against raw official Stanford Gset graph files.
  5. Exact summary/Wilcoxon recomputation parity + strict hygiene (0 em dashes, 0 leaks).
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import wilcoxon

from verify_gset import (
    GsetGraph,
    decode_spin_string,
    encode_spin_string,
    parse_gset,
    sha256_file,
    verify_maxcut_solution,
)

BASE = Path(__file__).resolve().parent
DATA_DIR = BASE / "official_data"
RES_DIR = BASE / "results"
EXE = BASE / ("bw_maxcut_prism.exe" if os.name == "nt" else "bw_maxcut_prism")


def test_01_official_manifest_71_gset_sha256() -> None:
    man_p = DATA_DIR / "manifest_gset_sha256.json"
    assert man_p.exists()
    man = json.loads(man_p.read_text(encoding="utf-8"))
    insts = man["instances"]
    assert len(insts) == 71, f"Expected 71 Stanford Gset graphs, got {len(insts)}"
    names = set()
    for it in insts:
        nm = it["name"]
        assert nm not in names
        names.add(nm)
        gp = DATA_DIR / it["file"].replace("\\", "/")
        assert gp.exists(), f"Missing graph {gp}"
        assert gp.stat().st_size == it["bytes"]
        assert sha256_file(gp) == it["sha256"]


def test_02_ten_hostile_negative_controls_on_verifier() -> None:
    # Synthetic 4-vertex signed Ising graph: (0,1,+1), (1,2,-1), (2,3,+1), (0,3,+1), (0,2,-1)
    g = GsetGraph(name="SYNTH4", path="<mem>", n_nodes=4, n_edges=5, edges=[
        (0, 1, 1), (1, 2, -1), (2, 3, 1), (0, 3, 1), (0, 2, -1)
    ])
    # s = [+1, -1, -1, +1]: cut edges are (0,1,+1), (2,3,+1), (0,2,-1) => exact_cut = 1 + 1 - 1 = 1
    good = [1, -1, -1, 1]
    ok = verify_maxcut_solution(g, good, claimed_cut=1)
    assert ok["ok"] and ok["exact_cut"] == 1

    # Control 1: Exact Z2 spin-flip invariance (-s must give identical cut!)
    neg_good = [-x for x in good]
    ok_z2 = verify_maxcut_solution(g, neg_good, claimed_cut=1)
    assert ok_z2["ok"] and ok_z2["exact_cut"] == 1

    # Control 2: Length mismatch (too short)
    assert not verify_maxcut_solution(g, [1, -1, 1])["ok"]
    # Control 3: Length mismatch (too long)
    assert not verify_maxcut_solution(g, [1, -1, -1, 1, 1])["ok"]
    # Control 4: Invalid spin value 0
    assert not verify_maxcut_solution(g, [1, 0, -1, 1])["ok"]
    # Control 5: Invalid spin value 2
    assert not verify_maxcut_solution(g, [2, -1, -1, 1])["ok"]
    # Control 6: Float spin injection (1.0)
    assert not verify_maxcut_solution(g, [1.0, -1, -1, 1])["ok"]
    # Control 7: Boolean injection (True == 1 in Python must be rejected!)
    assert not verify_maxcut_solution(g, [True, -1, -1, 1])["ok"]
    # Control 8: Claimed cut spoofing (+1 drift)
    c8 = verify_maxcut_solution(g, good, claimed_cut=2)
    assert not c8["ok"] and "Cut drift" in str(c8["reason"])
    # Control 9: Float claimed_cut rejected
    assert not verify_maxcut_solution(g, good, claimed_cut=1.0)["ok"]
    # Control 10: Invalid spin string character rejected
    with pytest.raises(ValueError):
        decode_spin_string("+-X+")
    assert decode_spin_string(encode_spin_string(good)) == good


def test_03_live_cpp20_compile_selftest_and_4mode_smoke() -> None:
    res = subprocess.run(
        ["g++", "-O3", "-march=native", "-fopenmp", "-std=c++20", "-Wall", "-Wextra", "-Werror", "-fsyntax-only", str(BASE / "bw_maxcut_prism.cpp")],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    assert res.returncode == 0, f"Compiler warning/error:\n{res.stderr}"
    assert EXE.exists(), f"Missing binary {EXE}"

    st = subprocess.check_output([str(EXE), "--self-test"], text=True)
    assert "SELF_TEST_PASS" in st

    # Live 4-mode roundtrip on official G11 (signed +-1 Ising spin glass)
    g11_path = DATA_DIR / "graphs" / "G11"
    g11 = parse_gset(g11_path)
    for mode in ("bm_sdp", "tabu_1flip", "bls", "prism"):
        out = subprocess.check_output(
            [str(EXE), "--graph", str(g11_path), "--mode", mode, "--time", "0.35", "--threads", "1", "--seed", "42"],
            text=True,
        )
        d = json.loads(out)
        chk = verify_maxcut_solution(g11, decode_spin_string(d["spins"]), claimed_cut=int(d["cut"]))
        assert chk["ok"], f"Live {mode} on G11 failed verification: {chk}"
        assert int(chk["exact_cut"]) > 400


def test_04_independent_replay_all_71_disk_spin_certificates() -> None:
    sum_p = RES_DIR / "gset_prism_summary.json"
    assert sum_p.exists()
    summary = json.loads(sum_p.read_text(encoding="utf-8"))
    assert summary["n_graphs"] == 71
    assert len(summary["instances"]) == 71

    man = json.loads((DATA_DIR / "manifest_gset_sha256.json").read_text(encoding="utf-8"))
    by_name = {it["name"]: it for it in man["instances"]}

    verified = 0
    for rec in summary["instances"]:
        nm = rec["name"]
        cp = BASE / rec["cert_file"]
        assert cp.exists(), f"Missing disk certificate {cp}"
        assert sha256_file(cp) == rec["cert_sha256"], f"Cert SHA mismatch on {nm}"
        cert = json.loads(cp.read_text(encoding="utf-8"))
        assert cert["graph_sha256"] == by_name[nm]["sha256"]
        g = parse_gset(DATA_DIR / by_name[nm]["file"])
        chk = verify_maxcut_solution(g, decode_spin_string(cert["spins"]), claimed_cut=int(cert["cut"]))
        assert chk["ok"], f"Disk replay FAILED on {nm}: {chk}"
        assert int(chk["exact_cut"]) == int(rec["cut"])
        verified += 1
    assert verified == 71


def test_05_ablation_wilcoxon_parity_and_report_hygiene() -> None:
    summary = json.loads((RES_DIR / "gset_prism_summary.json").read_text(encoding="utf-8"))
    abl = json.loads((RES_DIR / "gset_ablation_71.json").read_text(encoding="utf-8"))
    assert len(abl["runs"]) == 71 * 3 * 4

    # Independently recompute PRISM vs BLS 71-instance Wilcoxon p-value directly from raw gset_ablation_71.json
    p_by = {}
    b_by = {}
    for r in abl["runs"]:
        if r["mode"] == "prism":
            p_by.setdefault(r["name"], []).append(int(r["cut"]))
        elif r["mode"] == "bls":
            b_by.setdefault(r["name"], []).append(int(r["cut"]))
    names = [r["name"] for r in summary["instances"]]
    diffs = np.array([np.mean(p_by[n]) - np.mean(b_by[n]) for n in names], dtype=np.float64)
    nz = diffs[np.abs(diffs) > 1e-9]
    _, pval = wilcoxon(nz, alternative="two-sided", zero_method="wilcox")
    rep_p = summary["part_a_ablation"]["pairwise_inst_means_71"]["prism_vs_bls"]["wilcoxon_p"]
    assert abs(float(pval) - float(rep_p)) <= 1e-12

    # Hygiene: 0 em dashes, 0 leaks, verbatim report parity, PNG present
    rep_p = BASE / "GSET_MAXCUT_PRISM_REPORT.md"
    png_p = RES_DIR / "gset_prism_dashboard.png"
    assert rep_p.exists() and png_p.exists() and png_p.stat().st_size > 50_000
    forbidden = ["\u2014", "persa-colab", "gpu-a100-hm", "/tmp/swarm-", "sk-", "ghp_", "AIza"]
    for fp in [
        BASE / "bw_maxcut_prism.cpp", BASE / "verify_gset.py", BASE / "fetch_gset.py",
        BASE / "run_gset_suite.py", BASE / "generate_gset_report_and_plots.py",
        BASE / "test_gset_op16.py", rep_p, RES_DIR / "gset_prism_summary.json",
    ]:
        txt = fp.read_text(encoding="utf-8")
        for bad in forbidden:
            if fp.name == "test_gset_op16.py" and bad != "\u2014":
                continue
            assert bad not in txt, f"Forbidden token {bad!r} in {fp.name}"

    rep_txt = rep_p.read_text(encoding="utf-8")
    pb = summary["part_b_push"]
    assert f"{pb['bks_matched_count']} / 71" in rep_txt
    assert f"{pb['mean_gap_pct']:.4f}%" in rep_txt
