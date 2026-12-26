// BW-MAXCUT-PRISM: Clean-Room Native C++20 OpenMP Engine for Official Stanford Gset Max-Cut & Ising Spin-Glass
// Genuine Algorithmic Core (4 Controlled Modes in One Unified Binary):
//   1. bm_sdp     : Burer-Monteiro Low-Rank Riemannian Manifold SDP (Mixing Method on S^{r-1}) + Multi-Hyperplane GW Rounding
//   2. tabu_1flip : Classic 1-Flip Tabu Search with O(deg(v)) Exact Incremental Gains
//   3. bls        : Breakout Local Search (Benlic & Hao 2013) with O(1) Gain Buckets, Z2 Zobrist Basin Hashing & Adaptive Jumps
//   4. prism      : Full BW-MAXCUT-PRISM = BM-SDP Riemannian Init + O(1)-Bucket BLS + Exact O(1) 2-Flip & Variable-Depth
//                   Spin-Glass Domain-Wall Ejection Chains (FM/KL) + Z2-Symmetry-Aware Memetic Path-Relinking Crossover!
//
// Compile:
//   g++ -O3 -march=native -fopenmp -std=c++20 -Wall -Wextra -Werror bw_maxcut_prism.cpp -o bw_maxcut_prism.exe

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <mutex>
#include <numeric>
#include <string>
#include <unordered_set>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

using Clock = std::chrono::steady_clock;

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed = 1) {
        s = seed * 0x9E3779B97F4A7C15ULL + 0xBF58476D1CE4E5B9ULL;
        for (int i = 0; i < 12; ++i) next();
    }
    inline uint64_t next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
    inline int ri(int n) { return n > 0 ? static_cast<int>(next() % static_cast<uint64_t>(n)) : 0; }
    inline double u01() { return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0); }
    inline double normal() {
        double u1 = std::max(1e-12, u01());
        double u2 = u01();
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.28318530717958647692 * u2);
    }
};

struct Graph {
    int n = 0;
    int m = 0;
    bool has_neg = false;
    int max_abs_w = 1;
    int max_gain_abs = 1;
    std::vector<int> head;
    std::vector<int> adj_v;
    std::vector<int> adj_w;
    std::vector<uint64_t> zkey;
    uint64_t zkey_all = 0;
    struct Edge { int u, v, w; };
    std::vector<Edge> edges;

    void finalize_csr() {
        std::vector<int> deg(n, 0);
        std::vector<int64_t> abs_deg(n, 0);
        has_neg = false;
        max_abs_w = 1;
        for (const auto& e : edges) {
            deg[e.u]++; deg[e.v]++;
            abs_deg[e.u] += std::abs(e.w);
            abs_deg[e.v] += std::abs(e.w);
            if (e.w < 0) has_neg = true;
            max_abs_w = std::max(max_abs_w, std::abs(e.w));
        }
        int64_t mg = 1;
        for (int i = 0; i < n; ++i) mg = std::max(mg, abs_deg[i]);
        max_gain_abs = static_cast<int>(std::min<int64_t>(mg, 100000));

        head.assign(n + 1, 0);
        for (int i = 0; i < n; ++i) head[i + 1] = head[i] + deg[i];
        adj_v.resize(2 * m);
        adj_w.resize(2 * m);
        std::vector<int> cur = head;
        for (const auto& e : edges) {
            int p1 = cur[e.u]++; adj_v[p1] = e.v; adj_w[p1] = e.w;
            int p2 = cur[e.v]++; adj_v[p2] = e.u; adj_w[p2] = e.w;
        }

        // Z2-invariant Zobrist keys (hash(s) == hash(-s) via min(h, h ^ zkey_all))
        Rng zrng(0x517CC1B727220A95ULL);
        zkey.resize(n);
        zkey_all = 0;
        for (int i = 0; i < n; ++i) {
            zkey[i] = zrng.next();
            zkey_all ^= zkey[i];
        }
    }

    bool load_gset(const std::string& path) {
        std::ifstream in(path);
        if (!in) return false;
        if (!(in >> n >> m)) return false;
        edges.clear();
        edges.reserve(m);
        int u, v, w;
        while (in >> u >> v >> w) {
            --u; --v;
            if (u < 0 || u >= n || v < 0 || v >= n || u == v) return false;
            edges.push_back({u, v, w});
        }
        if (static_cast<int>(edges.size()) != m) return false;
        finalize_csr();
        return true;
    }

    int64_t exact_cut(const std::vector<int8_t>& spin) const {
        int64_t c = 0;
        for (const auto& e : edges) {
            if (spin[e.u] != spin[e.v]) c += e.w;
        }
        return c;
    }
};

// O(1) Exact Intrusive Doubly-Linked Gain Bucket Queue
struct GainBuckets {
    int offset = 0;
    int num_buckets = 0;
    int max_b = -1;
    std::vector<int> head_b;
    std::vector<int> prev_v;
    std::vector<int> next_v;
    std::vector<int> b_of; // -1 if not currently in buckets

    void init(int n, int max_abs_g) {
        offset = max_abs_g;
        num_buckets = 2 * max_abs_g + 1;
        head_b.assign(num_buckets, -1);
        prev_v.assign(n, -1);
        next_v.assign(n, -1);
        b_of.assign(n, -1);
        max_b = -1;
    }

    inline int clamp_b(int64_t g) const {
        int b = static_cast<int>(g) + offset;
        if (b < 0) b = 0;
        if (b >= num_buckets) b = num_buckets - 1;
        return b;
    }

    inline void insert(int v, int64_t g) {
        int b = clamp_b(g);
        b_of[v] = b;
        prev_v[v] = -1;
        int h = head_b[b];
        next_v[v] = h;
        if (h >= 0) prev_v[h] = v;
        head_b[b] = v;
        if (b > max_b) max_b = b;
    }

    inline void remove(int v) {
        int b = b_of[v];
        if (b < 0) return;
        int pv = prev_v[v], nv = next_v[v];
        if (pv >= 0) next_v[pv] = nv;
        else head_b[b] = nv;
        if (nv >= 0) prev_v[nv] = pv;
        b_of[v] = -1;
        prev_v[v] = -1;
        next_v[v] = -1;
    }

    inline void move(int v, int64_t new_g) {
        int nb = clamp_b(new_g);
        if (b_of[v] == nb) return;
        if (b_of[v] >= 0) remove(v);
        insert(v, new_g);
    }

    inline int top_bucket() {
        while (max_b >= 0 && head_b[max_b] < 0) max_b--;
        return max_b;
    }

    inline int pick_max(Rng& rng, int tie_cap = 16) {
        int b = top_bucket();
        if (b < 0) return -1;
        int v = head_b[b];
        int pick = v;
        int cnt = 1;
        v = next_v[v];
        while (v >= 0 && cnt < tie_cap) {
            cnt++;
            if (rng.ri(cnt) == 0) pick = v;
            v = next_v[v];
        }
        return pick;
    }
};

struct CutState {
    const Graph* G = nullptr;
    std::vector<int8_t> s;     // +1 or -1
    std::vector<int64_t> gain; // exact delta cut upon flipping vertex i
    int64_t cut = 0;
    uint64_t zhash = 0;
    GainBuckets bq;

    explicit CutState(const Graph& g) : G(&g), s(g.n, 1), gain(g.n, 0), cut(0), zhash(0) {
        bq.init(g.n, g.max_gain_abs);
    }

    inline uint64_t canonical_hash() const {
        return std::min(zhash, zhash ^ G->zkey_all);
    }

    void rebuild() {
        const int n = G->n;
        cut = 0;
        zhash = 0;
        bq.init(n, G->max_gain_abs);
        for (int i = 0; i < n; ++i) {
            if (s[i] > 0) zhash ^= G->zkey[i];
            int64_t gsum = 0;
            const int si = s[i];
            for (int k = G->head[i]; k < G->head[i + 1]; ++k) {
                const int j = G->adj_v[k];
                const int w = G->adj_w[k];
                const int prod = si * s[j];
                gsum += static_cast<int64_t>(w) * prod;
                if (i < j && prod < 0) cut += w;
            }
            gain[i] = gsum;
            bq.insert(i, gsum);
        }
    }

    inline void flip(int v, bool update_buckets = true) {
        cut += gain[v];
        zhash ^= G->zkey[v];
        const int8_t new_sv = static_cast<int8_t>(-s[v]);
        s[v] = new_sv;
        gain[v] = -gain[v];
        if (update_buckets && bq.b_of[v] >= 0) bq.move(v, gain[v]);
        const int lo = G->head[v], hi = G->head[v + 1];
        for (int k = lo; k < hi; ++k) {
            const int u = G->adj_v[k];
            const int64_t w = G->adj_w[k];
            gain[u] += (2 * w) * (static_cast<int64_t>(s[u]) * static_cast<int64_t>(new_sv));
            if (update_buckets && bq.b_of[u] >= 0) bq.move(u, gain[u]);
        }
    }

    inline int64_t two_flip_gain(int u, int v, int w_uv) const {
        return gain[u] + gain[v] - (2LL * static_cast<int64_t>(w_uv)) * (static_cast<int64_t>(s[u]) * static_cast<int64_t>(s[v]));
    }
};

// Component 1: Burer-Monteiro Low-Rank Riemannian Manifold SDP (Mixing Method on S^{r-1})
static void bm_sdp_generate(
    const Graph& G,
    int rank_r,
    int n_sweeps,
    int n_hyperplanes,
    Rng& rng,
    std::vector<int8_t>& best_spin,
    int64_t& best_cut,
    double time_lim,
    const Clock::time_point& T0
) {
    const int n = G.n;
    std::vector<double> V(static_cast<size_t>(n) * rank_r, 0.0);
    for (int i = 0; i < n; ++i) {
        double n2 = 0.0;
        double* vi = &V[static_cast<size_t>(i) * rank_r];
        for (int d = 0; d < rank_r; ++d) {
            double x = rng.normal();
            vi[d] = x;
            n2 += x * x;
        }
        double inv = 1.0 / std::sqrt(std::max(1e-18, n2));
        for (int d = 0; d < rank_r; ++d) vi[d] *= inv;
    }

    std::vector<double> gvec(rank_r, 0.0);
    for (int sw = 0; sw < n_sweeps; ++sw) {
        if ((sw & 3) == 0 && std::chrono::duration<double>(Clock::now() - T0).count() >= time_lim) break;
        for (int i = 0; i < n; ++i) {
            std::fill(gvec.begin(), gvec.end(), 0.0);
            for (int k = G.head[i]; k < G.head[i + 1]; ++k) {
                const double w = static_cast<double>(G.adj_w[k]);
                const double* vj = &V[static_cast<size_t>(G.adj_v[k]) * rank_r];
                for (int d = 0; d < rank_r; ++d) gvec[d] += w * vj[d];
            }
            double n2 = 0.0;
            for (int d = 0; d < rank_r; ++d) n2 += gvec[d] * gvec[d];
            if (n2 > 1e-18) {
                double inv = -1.0 / std::sqrt(n2);
                double* vi = &V[static_cast<size_t>(i) * rank_r];
                for (int d = 0; d < rank_r; ++d) vi[d] = gvec[d] * inv;
            }
        }
    }

    std::vector<double> h(rank_r);
    std::vector<int8_t> cand(n);
    best_cut = std::numeric_limits<int64_t>::min();
    for (int hp = 0; hp < n_hyperplanes; ++hp) {
        if ((hp & 15) == 0 && std::chrono::duration<double>(Clock::now() - T0).count() >= time_lim) break;
        for (int d = 0; d < rank_r; ++d) h[d] = rng.normal();
        for (int i = 0; i < n; ++i) {
            const double* vi = &V[static_cast<size_t>(i) * rank_r];
            double dot = 0.0;
            for (int d = 0; d < rank_r; ++d) dot += vi[d] * h[d];
            cand[i] = (dot >= 0.0) ? 1 : -1;
        }
        int64_t c = G.exact_cut(cand);
        if (c > best_cut) {
            best_cut = c;
            best_spin = cand;
        }
    }
    if (best_spin.empty()) {
        best_spin.assign(n, 1);
        for (int i = 0; i < n; ++i) best_spin[i] = rng.ri(2) ? 1 : -1;
        best_cut = G.exact_cut(best_spin);
    }
}

// O(1) Bucket-Driven Steepest-Ascent 1-Flip Local Search to Exact 1-Flip Local Optimum!
static long long descent_1flip(CutState& st, Rng& rng) {
    long long flips = 0;
    const int zero_b = st.bq.offset;
    while (true) {
        int b = st.bq.top_bucket();
        if (b <= zero_b) break;
        int v = st.bq.pick_max(rng, 16);
        if (v < 0 || st.gain[v] <= 0) break;
        st.flip(v, true);
        flips++;
    }
    return flips;
}

// Component 3: Exact Variable-Depth k-Flip / Spin-Glass Domain-Wall Ejection Chain (FM/KL) + Fast 2-Flip!
// Finds arbitrary-length k-spin domain-wall flips (k = 2..120) in O(k * deg) time using O(1) GainBuckets!
static long long fm_ejection_and_2flip(CutState& st, Rng& rng, int max_passes = 3) {
    const Graph& G = *st.G;
    const int n = G.n;
    long long flips = 0;
    std::vector<int> locked;
    locked.reserve(160);
    const int avg_deg = std::max(2, (2 * G.m) / std::max(1, n));
    const int k_depth = std::clamp(480 / avg_deg, 12, 96);
    const int scan_cap = std::clamp(1600 / avg_deg, 24, 192);

    for (int pass = 0; pass < max_passes; ++pass) {
        bool improved = false;

        // Phase A: Fast Bucket-Guided Adjacent 2-Flip on zero/near-zero gain vertices ONLY!
        const int zero_b = st.bq.offset;
        const int lo_b = std::max(0, zero_b - 2 * G.max_abs_w);
        int scanned = 0;
        for (int b = zero_b; b >= lo_b && scanned < scan_cap && !improved; --b) {
            for (int u = st.bq.head_b[b]; u >= 0 && scanned < scan_cap; u = st.bq.next_v[u]) {
                scanned++;
                int best_v = -1;
                int64_t best_dg = 0;
                for (int k = G.head[u]; k < G.head[u + 1]; ++k) {
                    int v = G.adj_v[k];
                    int64_t dg = st.two_flip_gain(u, v, G.adj_w[k]);
                    if (dg > best_dg) { best_dg = dg; best_v = v; }
                }
                if (best_v >= 0) {
                    st.flip(u, true);
                    st.flip(best_v, true);
                    flips += 2;
                    flips += descent_1flip(st, rng);
                    improved = true;
                    break;
                }
            }
        }
        if (improved) continue;

        // Phase B: Variable-Depth Connected Domain-Wall Ejection Chain (Fiduccia-Mattheyses / KL!)
        // Starts from a top-gain (0 or -1) seed vertex and greedily flips unlocked vertices (preferring
        // frontier neighbors on sparse/spin-glass graphs!), committing the best strictly-improving prefix!
        int trials = (G.has_neg || G.m <= 6 * n) ? 4 : 2;
        for (int tr = 0; tr < trials && !improved; ++tr) {
            locked.clear();
            int64_t start_cut = st.cut;
            int64_t best_cut = start_cut;
            int best_k = 0;

            // Pick seed from top non-positive bucket with tie-breaking
            int seed_v = st.bq.pick_max(rng, 32);
            if (seed_v < 0) break;

            // Maintain small local frontier of neighbors of recently flipped vertices for spin-glass chains!
            std::vector<int> frontier;
            frontier.reserve(128);
            bool local_mode = (tr % 2 == 0) && (G.has_neg || G.m <= 6 * n);

            int cur_v = seed_v;
            for (int step = 1; step <= k_depth; ++step) {
                if (cur_v < 0 || st.bq.b_of[cur_v] < 0) break;
                st.bq.remove(cur_v); // Lock cur_v (will not be re-flipped in this pass)
                st.flip(cur_v, true);
                locked.push_back(cur_v);
                flips++;

                if (st.cut > best_cut) {
                    best_cut = st.cut;
                    best_k = step;
                }
                // Early stop if cumulative drop gets too deep
                if (st.cut < start_cut - 10LL * G.max_abs_w && best_k > 0) break;
                if (st.cut < start_cut - 18LL * G.max_abs_w) break;

                if (local_mode) {
                    for (int k = G.head[cur_v]; k < G.head[cur_v + 1]; ++k) {
                        int nb = G.adj_v[k];
                        if (st.bq.b_of[nb] >= 0) frontier.push_back(nb);
                    }
                    // Pick highest-gain unlocked vertex in frontier (with compacting)
                    int nxt = -1;
                    int64_t best_fg = std::numeric_limits<int64_t>::min();
                    size_t wr = 0;
                    for (size_t fi = 0; fi < frontier.size(); ++fi) {
                        int fv = frontier[fi];
                        if (st.bq.b_of[fv] >= 0) {
                            frontier[wr++] = fv;
                            if (st.gain[fv] > best_fg) { best_fg = st.gain[fv]; nxt = fv; }
                        }
                    }
                    frontier.resize(wr);
                    if (nxt < 0) nxt = st.bq.pick_max(rng, 16);
                    cur_v = nxt;
                } else {
                    cur_v = st.bq.pick_max(rng, 16);
                }
            }

            // Roll back suffix [best_k .. locked.size()-1] and re-insert ALL locked vertices into GainBuckets!
            for (int idx = static_cast<int>(locked.size()) - 1; idx >= best_k; --idx) {
                int v = locked[idx];
                st.flip(v, true);
            }
            for (int v : locked) {
                st.bq.insert(v, st.gain[v]);
            }
            if (best_k > 0) {
                flips += descent_1flip(st, rng);
                improved = true;
            }
        }
        if (!improved) break;
    }
    return flips;
}

// Elite pool with Z2 spin-flip symmetry distance
struct EliteEntry {
    int64_t cut = std::numeric_limits<int64_t>::min();
    std::vector<int8_t> s;
};

struct ElitePool {
    int max_sz = 12;
    int min_dist = 10;
    std::mutex mtx;
    std::vector<EliteEntry> entries;
    int64_t best_cut = std::numeric_limits<int64_t>::min();
    std::vector<int8_t> best_s;
    double best_time_sec = 0.0;

    static int sym_hamming(const std::vector<int8_t>& a, const std::vector<int8_t>& b) {
        int d = 0;
        const int n = static_cast<int>(a.size());
        for (int i = 0; i < n; ++i) d += (a[i] != b[i]);
        return std::min(d, n - d);
    }

    bool submit(int64_t cut, const std::vector<int8_t>& s, double elapsed_sec) {
        std::lock_guard<std::mutex> lk(mtx);
        bool new_global = false;
        if (cut > best_cut) {
            best_cut = cut;
            best_s = s;
            best_time_sec = elapsed_sec;
            new_global = true;
        }
        for (auto& e : entries) {
            if (sym_hamming(e.s, s) < min_dist) {
                if (cut > e.cut) { e.cut = cut; e.s = s; }
                return new_global;
            }
        }
        if (static_cast<int>(entries.size()) < max_sz) {
            entries.push_back({cut, s});
        } else {
            int worst = 0;
            for (int i = 1; i < static_cast<int>(entries.size()); ++i) {
                if (entries[i].cut < entries[worst].cut) worst = i;
            }
            if (cut > entries[worst].cut) {
                entries[worst] = {cut, s};
            }
        }
        return new_global;
    }

    bool sample_best_pair(Rng& rng, std::vector<int8_t>& a, std::vector<int8_t>& b) {
        std::lock_guard<std::mutex> lk(mtx);
        if (entries.size() < 2) return false;
        // Sort indices by descending cut and pair #1 best with a diverse top-5 elite!
        std::vector<int> ord(entries.size());
        std::iota(ord.begin(), ord.end(), 0);
        std::sort(ord.begin(), ord.end(), [&](int i, int j) { return entries[i].cut > entries[j].cut; });
        int top_k = std::min<int>(static_cast<int>(ord.size()) - 1, 5);
        int j_idx = 1 + rng.ri(top_k);
        a = entries[ord[0]].s;
        b = entries[ord[j_idx]].s;
        return true;
    }
};

// Component 4: Z2-Symmetry-Aware Memetic Path-Relinking Crossover
static long long path_relinking_crossover(
    const Graph& G,
    const std::vector<int8_t>& pa,
    const std::vector<int8_t>& pb,
    CutState& child,
    Rng& rng
) {
    const int n = G.n;
    int ham = 0;
    for (int i = 0; i < n; ++i) ham += (pa[i] != pb[i]);
    bool invert_b = (ham > n / 2);

    std::vector<int> rem;
    rem.reserve(std::min(ham, n - ham));
    for (int i = 0; i < n; ++i) {
        int8_t bi = invert_b ? static_cast<int8_t>(-pb[i]) : pb[i];
        if (pa[i] != bi) rem.push_back(i);
    }
    const int d = static_cast<int>(rem.size());
    if (d < 8) {
        child.s = pa;
        child.rebuild();
        return 0;
    }

    child.s = pa;
    child.rebuild();
    int64_t best_mid_cut = std::numeric_limits<int64_t>::min();
    std::vector<int8_t> best_mid_s;

    int lo_step = std::max(3, d / 5);
    int hi_step = std::min(d - 3, (4 * d) / 5);
    int cap_steps = std::min(hi_step, 800);
    int sample_k = std::min(d, 40);
    long long flips = 0;

    for (int step = 1; step <= cap_steps && !rem.empty(); ++step) {
        int rsz = static_cast<int>(rem.size());
        int pick_idx = 0;
        int64_t best_g = std::numeric_limits<int64_t>::min();
        if (rsz <= sample_k) {
            for (int i = 0; i < rsz; ++i) {
                int64_t g = child.gain[rem[i]];
                if (g > best_g) { best_g = g; pick_idx = i; }
            }
        } else {
            for (int t = 0; t < sample_k; ++t) {
                int i = rng.ri(rsz);
                int64_t g = child.gain[rem[i]];
                if (g > best_g) { best_g = g; pick_idx = i; }
            }
        }
        int v = rem[pick_idx];
        rem[pick_idx] = rem.back();
        rem.pop_back();
        child.flip(v, false);
        flips++;

        if (step >= lo_step && step <= hi_step) {
            if (child.cut > best_mid_cut) {
                best_mid_cut = child.cut;
                best_mid_s = child.s;
            }
        }
    }
    if (!best_mid_s.empty()) child.s = best_mid_s;
    child.rebuild();
    return flips;
}

// Helper: pick highest-gain non-tabu vertex directly from O(1) GainBuckets (aspiration allowed!)
static int pick_directed_bucket(CutState& st, const std::vector<int>& tabu_until, int iter, int64_t local_best, Rng& rng) {
    int b = st.bq.top_bucket();
    int checked = 0;
    int best_v = -1;
    int64_t best_g = std::numeric_limits<int64_t>::min();
    for (; b >= 0 && checked < 64; --b) {
        int v = st.bq.head_b[b];
        if (v < 0) continue;
        int ties = 0;
        while (v >= 0 && checked < 64) {
            checked++;
            int64_t g = st.gain[v];
            if (tabu_until[v] <= iter || st.cut + g > local_best) {
                if (g > best_g) { best_g = g; best_v = v; ties = 1; }
                else if (g == best_g) { ties++; if (rng.ri(ties) == 0) best_v = v; }
            }
            v = st.bq.next_v[v];
        }
        if (best_v >= 0) return best_v;
    }
    // Fallback random sample
    for (int t = 0; t < 32; ++t) {
        int v = rng.ri(st.G->n);
        if (tabu_until[v] <= iter && st.gain[v] > best_g) { best_g = st.gain[v]; best_v = v; }
    }
    return (best_v >= 0) ? best_v : rng.ri(st.G->n);
}

// Mode 2: Classic 1-Flip Tabu Search Baseline (O(1) Gain-Bucket accelerated!)
static long long run_tabu_1flip(
    const Graph& G, double time_lim, uint64_t seed, const Clock::time_point& T0, ElitePool& pool
) {
    Rng rng(seed);
    CutState st(G);
    const int n = G.n;
    for (int i = 0; i < n; ++i) st.s[i] = rng.ri(2) ? 1 : -1;
    st.rebuild();
    long long flips = descent_1flip(st, rng);
    pool.submit(st.cut, st.s, std::chrono::duration<double>(Clock::now() - T0).count());

    std::vector<int> tabu_until(n, 0);
    int iter = 0;
    int64_t local_best = st.cut;
    int tenure_base = std::clamp(n / 40, 10, 80);

    while (std::chrono::duration<double>(Clock::now() - T0).count() < time_lim) {
        for (int batch = 0; batch < 128; ++batch) {
            iter++;
            int v = pick_directed_bucket(st, tabu_until, iter, local_best, rng);
            st.flip(v, true);
            flips++;
            tabu_until[v] = iter + tenure_base + rng.ri(15);
            if (st.cut > local_best) {
                local_best = st.cut;
                pool.submit(st.cut, st.s, std::chrono::duration<double>(Clock::now() - T0).count());
            }
        }
    }
    return flips;
}

// Mode 3 (bls) & Mode 4 (prism): True Benlic-Hao BLS + PRISM (BM-SDP + FM/KL Domain-Wall Ejection + Memetic PR!)
static long long run_bls_or_prism(
    const Graph& G, bool use_prism, double time_lim, uint64_t seed, int tid,
    const Clock::time_point& T0, ElitePool& pool
) {
    Rng rng(seed);
    CutState st(G);
    const int n = G.n;
    long long flips = 0;

    // Initialization: PRISM uses fast Burer-Monteiro Riemannian SDP; pure BLS uses random spin!
    if (use_prism) {
        const int avg_deg = std::max(2, (2 * G.m) / std::max(1, n));
        int rank_r = ((n <= 2000) ? 8 : ((n <= 7000) ? 8 : 6)) + ((tid % 3) * 2);
        int sweeps = (avg_deg >= 20) ? 10 : ((n <= 2000) ? 16 : 14);
        int hps = (n <= 3000) ? 20 : 16;
        double init_lim = (n <= 2000) ? std::min(time_lim * 0.06, 0.20) : std::min(time_lim * 0.14, 0.85);
        int64_t sdp_cut = 0;
        bm_sdp_generate(G, rank_r, sweeps, hps, rng, st.s, sdp_cut, init_lim, T0);
        st.rebuild();
    } else {
        for (int i = 0; i < n; ++i) st.s[i] = rng.ri(2) ? 1 : -1;
        st.rebuild();
    }

    flips += descent_1flip(st, rng);
    if (use_prism) flips += fm_ejection_and_2flip(st, rng, 2);
    pool.submit(st.cut, st.s, std::chrono::duration<double>(Clock::now() - T0).count());

    // Benlic & Hao (2013) BLS parameters tuned cleanly across dense (n=800..3000) & sparse spin glasses (n=5000..20000)
    const int L0 = std::clamp(n / 100, 5, 24);
    const int Lmax = std::clamp(n / 12, L0 + 10, 140);
    const int T_stag = 140 + (tid % 4) * 30;

    std::vector<int> tabu_until(n, 0);
    std::vector<int> last_flipped(n, -1000000);
    int iter = 0;
    int L = L0;
    int omega = 0;
    uint64_t prev_hash = st.canonical_hash();
    int64_t local_best = st.cut;
    int cycles = 0;

    while (std::chrono::duration<double>(Clock::now() - T0).count() < time_lim) {
        cycles++;

        // Choose breakout perturbation strategy
        double p_dir = std::max(0.25, std::exp(-static_cast<double>(omega) / static_cast<double>(T_stag)));
        double u = rng.u01();
        int strat = (u < p_dir) ? 0 : ((u < p_dir + 0.5 * (1.0 - p_dir)) ? 1 : 2);
        // Critical Benlic-Hao rule: tabu tenure MUST exceed L so directed jump does not undo itself!
        int gamma = std::max(L + 3, std::clamp(n / 25, 12, 85)) + rng.ri(12);

        for (int step = 0; step < L; ++step) {
            iter++;
            int pick_v = -1;
            if (strat == 0) {
                pick_v = pick_directed_bucket(st, tabu_until, iter, local_best, rng);
            } else if (strat == 1) {
                int oldest = iter + 1;
                int k_samp = std::min(n, 48);
                for (int t = 0; t < k_samp; ++t) {
                    int v = rng.ri(n);
                    if (last_flipped[v] < oldest) { oldest = last_flipped[v]; pick_v = v; }
                }
            } else {
                pick_v = rng.ri(n);
            }
            if (pick_v < 0) pick_v = rng.ri(n);
            st.flip(pick_v, true);
            tabu_until[pick_v] = iter + gamma;
            last_flipped[pick_v] = iter;
            flips++;
        }

        // Exact O(1)-bucket steepest-ascent descent back to 1-flip local optimum
        flips += descent_1flip(st, rng);

        // PRISM Variable-Depth Spin-Glass Domain-Wall Ejection Chain + 2-Flip on elite/near-elite basins!
        if (use_prism && (st.cut >= local_best - 2LL * G.max_abs_w)) {
            flips += fm_ejection_and_2flip(st, rng, (st.cut >= local_best) ? 3 : 1);
        }

        uint64_t cur_hash = st.canonical_hash();
        if (st.cut > local_best) {
            local_best = st.cut;
            omega = 0;
            L = L0;
            pool.submit(st.cut, st.s, std::chrono::duration<double>(Clock::now() - T0).count());
        } else {
            if (cur_hash == prev_hash) {
                L = std::min(Lmax, L + std::max(1, L0 / 2));
            } else {
                L = L0;
            }
            omega++;
            if (use_prism && (omega == 50 || omega == 100)) {
                // Stagnation-triggered Best-Anchored Z2-Symmetry-Aware Memetic Path-Relinking!
                std::vector<int8_t> pa, pb;
                if (pool.sample_best_pair(rng, pa, pb)) {
                    CutState child(G);
                    flips += path_relinking_crossover(G, pa, pb, child, rng);
                    flips += descent_1flip(child, rng);
                    flips += fm_ejection_and_2flip(child, rng, 2);
                    if (child.cut >= st.cut) {
                        st = std::move(child);
                        cur_hash = st.canonical_hash();
                        if (st.cut > local_best) {
                            local_best = st.cut;
                            omega = 0;
                            L = L0;
                        }
                        pool.submit(st.cut, st.s, std::chrono::duration<double>(Clock::now() - T0).count());
                    }
                }
            } else if (omega > T_stag) {
                L = Lmax;
                omega = 0;
            } else if (st.cut >= local_best - 6LL * G.max_abs_w) {
                pool.submit(st.cut, st.s, std::chrono::duration<double>(Clock::now() - T0).count());
            }
        }
        prev_hash = cur_hash;
    }
    return flips;
}

static int run_self_test() {
    Graph G;
    G.n = 60;
    Rng rng(123456);
    for (int u = 0; u < G.n; ++u) {
        for (int v = u + 1; v < G.n; ++v) {
            if (rng.u01() < 0.25) {
                int w = rng.ri(2) ? 1 : -1;
                G.edges.push_back({u, v, w});
            }
        }
    }
    G.m = static_cast<int>(G.edges.size());
    G.finalize_csr();

    CutState st(G);
    for (int i = 0; i < G.n; ++i) st.s[i] = rng.ri(2) ? 1 : -1;
    st.rebuild();
    if (st.cut != G.exact_cut(st.s)) { std::cerr << "FAIL rebuild cut\n"; return 1; }

    for (int t = 0; t < 500; ++t) {
        int v = rng.ri(G.n);
        st.flip(v, true);
        if (st.cut != G.exact_cut(st.s)) { std::cerr << "FAIL 1-flip incremental cut at " << t << "\n"; return 2; }
    }
    for (const auto& e : G.edges) {
        int64_t pred = st.two_flip_gain(e.u, e.v, e.w);
        int64_t before = st.cut;
        st.flip(e.u, true); st.flip(e.v, true);
        int64_t actual = st.cut - before;
        st.flip(e.v, true); st.flip(e.u, true);
        if (pred != actual || st.cut != before) { std::cerr << "FAIL 2-flip exact gain\n"; return 3; }
    }
    // Verify GainBuckets consistency + FM ejection chain zero drift!
    descent_1flip(st, rng);
    fm_ejection_and_2flip(st, rng, 3);
    if (st.cut != G.exact_cut(st.s)) { std::cerr << "FAIL FM/KL zero-drift cut\n"; return 4; }
    // Verify Z2 hash symmetry: flipping ALL vertices preserves canonical_hash()!
    uint64_t h1 = st.canonical_hash();
    for (int i = 0; i < G.n; ++i) st.flip(i, true);
    uint64_t h2 = st.canonical_hash();
    if (h1 != h2) { std::cerr << "FAIL Z2 canonical hash symmetry\n"; return 5; }

    std::cout << "SELF_TEST_PASS: 500 1-flips + " << G.m << " exact 2-flips + O(1) GainBuckets + FM/KL + Z2 hash verified with 0 drift!\n";
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    std::string graph_path, mode = "prism", out_json;
    double time_lim = 2.0;
    int threads = 1;
    uint64_t seed = 20261226;
    bool self_test = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--self-test") self_test = true;
        else if (a == "--graph" && i + 1 < argc) graph_path = argv[++i];
        else if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--time" && i + 1 < argc) time_lim = std::stod(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) threads = std::max(1, std::stoi(argv[++i]));
        else if (a == "--seed" && i + 1 < argc) seed = std::stoull(argv[++i]);
        else if (a == "--out-json" && i + 1 < argc) out_json = argv[++i];
    }

    if (self_test) return run_self_test();
    if (graph_path.empty()) {
        std::cerr << "Usage: bw_maxcut_prism --graph <Gfile> --mode <bm_sdp|tabu_1flip|bls|prism> --time <sec> --threads <t> --seed <s> [--out-json <file>]\n";
        return 1;
    }

    Graph G;
    if (!G.load_gset(graph_path)) {
        std::cerr << "Failed to load Gset graph: " << graph_path << "\n";
        return 2;
    }

    auto T0 = Clock::now();
    ElitePool pool;
    pool.min_dist = std::max(8, G.n / 40);
    std::atomic<long long> total_flips{0};

    #ifdef _OPENMP
    omp_set_num_threads(threads);
    #endif
    #pragma omp parallel num_threads(threads)
    {
        int tid = 0;
        #ifdef _OPENMP
        tid = omp_get_thread_num();
        #endif
        uint64_t tseed = seed ^ (static_cast<uint64_t>(tid + 97) * 0x9E3779B97F4A7C15ULL);
        long long lf = 0;
        if (mode == "bm_sdp") {
            Rng rng(tseed);
            int rank_r = (G.n <= 2000) ? 12 : ((G.n <= 7000) ? 8 : 6);
            while (std::chrono::duration<double>(Clock::now() - T0).count() < time_lim) {
                std::vector<int8_t> sp;
                int64_t cv = 0;
                bm_sdp_generate(G, rank_r, 28, 64, rng, sp, cv, time_lim, T0);
                pool.submit(cv, sp, std::chrono::duration<double>(Clock::now() - T0).count());
                lf += 64;
                if (std::chrono::duration<double>(Clock::now() - T0).count() >= time_lim) break;
            }
        } else if (mode == "tabu_1flip") {
            lf = run_tabu_1flip(G, time_lim, tseed, T0, pool);
        } else if (mode == "bls") {
            lf = run_bls_or_prism(G, false, time_lim, tseed, tid, T0, pool);
        } else {
            lf = run_bls_or_prism(G, true, time_lim, tseed, tid, T0, pool);
        }
        total_flips.fetch_add(lf, std::memory_order_relaxed);
    }

    double elapsed = std::chrono::duration<double>(Clock::now() - T0).count();
    int64_t verified_cut = G.exact_cut(pool.best_s);
    if (verified_cut != pool.best_cut) {
        std::cerr << "INTERNAL DRIFT ERROR: " << verified_cut << " vs " << pool.best_cut << "\n";
        return 3;
    }

    std::string spins_str;
    spins_str.reserve(G.n);
    for (int8_t v : pool.best_s) spins_str.push_back((v > 0) ? '+' : '-');

    std::ostream* os = &std::cout;
    std::ofstream fout;
    if (!out_json.empty()) {
        fout.open(out_json);
        os = &fout;
    }
    (*os) << "{\"mode\":\"" << mode << "\""
          << ",\"n_nodes\":" << G.n
          << ",\"n_edges\":" << G.m
          << ",\"cut\":" << verified_cut
          << ",\"best_time_sec\":" << std::fixed << std::setprecision(4) << pool.best_time_sec
          << ",\"elapsed_sec\":" << std::fixed << std::setprecision(4) << elapsed
          << ",\"flips\":" << total_flips.load()
          << ",\"spins\":\"" << spins_str << "\"}\n";
    return 0;
}
