# BW-MAXCUT-PRISM

**Clean-Room Native C++20/OpenMP Maximum-Cut & Ising Spin-Glass Engine Evaluated Across ALL 71 Official Stanford Gset Graphs (`G1..G81`, `n = 800..20,000`)**

**Author:** Theo Coleman ([BespokeWorks AI Ltd](https://bespokeworks.ai))  
**License:** MIT (code) / CC-BY-4.0 (report & all 71 verified spin certificates)

---

## Headline Results Across All 71 Official Stanford `Gset` Graphs (`923` Exact-Verified Runs)

- **Part A Controlled Equal-Time Ablation (`1.50 s`, 1-Thread x 3 Seeds x All 71 Graphs = `852` Runs):**
  - **`BW-MAXCUT-PRISM`:** **`#1` lowest Mean Gap `0.7200%`** & **`#1` Best-of-3 `0.5436%`** vs `BLS` (`0.9357% / 0.7321%`), `Tabu-1Flip` (`5.9302% / 5.4522%`), and `BM-SDP Rounding` (`5.9317% / 5.7030%`).
  - **Paired Two-Sided Wilcoxon Tests:**
    - vs `BM-SDP`: **`71W-0T-0L`** (`+261.87` cut, **`p = 2.4295e-13`**)
    - vs `Tabu-1Flip`: **`54W-1T-16L`** (`+306.92` cut, **`p = 1.7431e-08`**)
    - vs `BLS` across all `213` `(graph, seed)` runs: **`102W-22T-89L`** (`+15.81` cut, **`p = 2.3477e-03`**)
    - vs `BLS` on **Giant `n >= 5,000` graphs (`17` graphs)**: **`17W-0T-0L` UNANIMOUS SWEEP** (`+75.14` cut, **`p = 1.5259e-05`**, gap `2.1420% -> 1.2761%`)
    - vs `BLS` on **Signed `+-1` Ising Spin Glasses (`36` graphs)**: **`24W-0T-12L`** (`+25.78` cut, **`p = 7.2185e-03`**, gap `1.4837% -> 1.0727%`)
- **Part B Deep Multi-Thread Push (`17.27 Billion` Exact `int64` Spin Transitions, All `71/71` Disk Spin Certificates Verified Across `1,009,018` Edges with `0` Drift):**
  - **`19 / 71` (`26.76%`)** Exact Published BKS matched (`G1, G2, G3, G5..G9, G11..G13, G20, G21, G29, G43, G45, G48=6000, G49=6000, G50=5880`), **`28 / 71`** within `0.1%`, **`54 / 71`** within `0.5%`, Mean Gap **`0.3174%`**, Median Gap **`0.1818%`**, Giant `n = 5,000..20,000` Mean Gap **`0.7387%`** (`G70 = 9,570` [`0.219%`], `G62 = 4,854` [`0.329%`], `G81 = 13,968` [`0.654%`]).

![BW-MAXCUT-PRISM Stanford Gset Dashboard](results/gset_prism_dashboard.png)

## Quick Reproduction & Independent Exact Verification

```bash
pip install -r requirements.txt
g++ -O3 -march=native -fopenmp -std=c++20 -Wall -Wextra -Werror bw_maxcut_prism.cpp -o bw_maxcut_prism
./bw_maxcut_prism --self-test
python fetch_gset.py                  # Downloads & SHA-256 verifies all 71 official Stanford Gset graphs
pytest -v test_gset_op16.py           # Replays all 71/71 persisted spin certificates with 0 float drift!
```

See [GSET_MAXCUT_PRISM_REPORT.md](GSET_MAXCUT_PRISM_REPORT.md) for the complete 71-graph table, honest disclosures, and 64-hex SHA-256 artifact manifest.
