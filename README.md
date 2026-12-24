# `koszul4d-trinomial` (`v0.2.0`)

**Rate-Optimal Trinomial Koszul Quantum LDPC Codes with Single-Shot Decoding and Fold-Transversal Gates**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE) · [Software v0.2.0](CITATION.cff) · [Zenodo DOI `10.5281/zenodo.25513495`](https://doi.org/10.5281/zenodo.25513495)

The distance certificates distinguish the code from its measurement circuit. For K186, the reported X and Z code distances are both 9. The circuit distance is bounded between 5 and 9.

`koszul4d-trinomial` provides the complete, reproducible algebraic constructions, formal combinatorial verification of the universal $L$-independent Depth-13 syndrome-extraction schedule, shifted Hodge `Fold-CZ` finite-field gate certificates, 30-logical single-shot in-place escape circuits, serialized logical distance witnesses, and sustained $R = 32, W = 2$ streaming + $2\times 2$ factorial physical-mechanism ablation datasets for the **4D Trinomial Koszul qLDPC code family**.

## Physical qubits per logical qubit

```text
K186  ██████████████                   14.47
K270  ██████████████████████████       26.25
K378  █████████████████████████        24.50
K558  ███████████████████████████████  31.00
```

Counts include extraction ancillas. The codes differ in distance and block size, so this chart alone cannot rank their logical error rates.

## Verification

```bash
python -m pip install -e ".[dev]"
python -m pytest -v tests/test_trinomial_suite.py
python scripts/verify_all_certificates.py
```

All raw datasets and exact witnesses live in [`data/`](data/). The complete manuscript and 300-DPI figures live in [`paper/`](paper/).

## Code family

The project includes shifted Hodge Fold-CZ certificates, in-place escape circuits for 30 logical qubits and 32-round streaming benchmarks with a two-layer window.

Every member is a 5-term 4D multivariate Koszul complex $K(A_0, A_1, A_2, A_3)$ over $\mathbb{F}_2[\mathbb{Z}_L]$ built from four individually connected trinomials ($\gcd(a_i,b_i,L)=1$, $w(A_i)=3$) with pairwise disjoint nonzero modular differences (`c4 = 0/0`), bilateral metachecks of weight $w_M = 12$, a **provably universal $L$-independent Depth-13 interleaved CX schedule**, and **$L$ full-rank Depth-1 shifted Hodge `Fold-CZ` gates**:

| Code | $L$ | Parameters $[[n, k, d]]$ | Data Rate $k/n$ | Total Qubits $n + 8L$ | **Physical / Logical ($Q_{\mathrm{tot}}/k$)** | $w_S / w_M$ | $c_4$ (`Z`/`X`) | CX Depth | Depth-1 Logical `CZ` Pairs (Distinct Actions) | Distance Certification Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`K186`** *(Sidon opt.)* | `31` | **`[[186, 30, 9*]]`** | **`16.13%`** | `434` | **`14.47`** | `9 / 12` | `0 / 0` | `13` | `15` (`31/31`, $\mathbb{F}_{32}$, $\dim=5$) | **Exact MILP** $d_X=d_Z=9^*$; $d_{\mathrm{circ}}\in[5,9]$ (`R=1` & `R=2` MITM `17.25M` pairs + BP+OSD) |
| **`K270`** | `45` | **`[[270, 24, <=12]]`** | `8.89%` | `630` | `26.25` | `9 / 12` | `0 / 0` | `13` | `12` (`15/45`, $\mathbb{F}_{16}$, $\dim=4$) | Serialized verified witnesses `12/12` (upper bound; MILP lower bound open) |
| **`K378`** | `63` | **`[[378, 36, <=12]]`** | `9.52%` | `882` | `24.50` | `9 / 12` | `0 / 0` | `13` | `18` (`63/63`, $\mathbb{F}_{64}$, $\dim=6$) | Serialized verified witnesses `12/12` (upper bound; MILP lower bound open) |
| **`K558`** | `93` | **`[[558, 42, <=13]]`** | `7.53%` | `1,302` | `31.00` | `9 / 12` | `0 / 0` | `13` | `21` (`93/93`, $\mathbb{F}_4\times\mathbb{F}_{32}$, $\dim=7$; Depth-2 CRT sub-block ranks `12, 30, 42`) | Serialized verified witnesses `13/13` (upper bound; MILP lower bound open) |
| *Ref: MS-96* | `16` | `[[96, 6, 8*]]` | `6.25%` | `224` | `37.33` | `6 / 8` | — | `8` | `3` | Exact |
| *Ref: IBM Gross* | `72` | `[[144, 12, 12*]]` | `8.33%` | `288` | `24.00` | `6 / —` | `0 / 0` | `7` | — | Exact (2D, no single-shot metachecks) |

**Sidon Rate Ceiling (Theorem 1):** For any individually connected trinomial ($\gcd(a,b,L)=1$, odd $L$) vanishing on $m$ roots of unity, pairwise ratios are distinct in $\mu_L\setminus\{1\}$, giving $m(m-1) \le L - 1$ and $k/n = m/L \le (1 + \sqrt{4L-3})/(2L)$. Combined with the $4\times 6 = 24 \le L-1$ difference-disjointness floor ($L\ge 25$) and exhaustive enumeration over all odd $L\in[25, 43]$ (checking both individually and collectively connected quadruples in `scripts/verify_mathematical_proofs_v02.py`), **`K186 [[186, 30, 9*]]` (`5/31 = 16.13%`)** achieves the exact global rate optimum of individually connected $c_4=0$ cyclic trinomial 4D Koszul codes.

---

## Sustained `R = 32, W = 2` Streaming Benchmarks (0.00% OSD)

All codes were evaluated under an **identical sustained sliding-window $W = 2$ streaming protocol** (`R = 32` rounds, stride 1, buffer-column probability folding, residual syndrome carry forward, zero intermediate ideal readout, zero post-selection) using the open Apache-2.0 `Simd8RelayDecimDecoder` (`0.00%` OSD fallback). Here $\epsilon_L = 1 - (1 - p_{\mathrm{blk}})^{1/(kR)}$ denotes the normalized per-logical-qubit per-round equivalent error rate.

### A) Standard Superconducting `SI1000-1x` ($p = 2\times 10^{-3}, R = 32, W = 2$; combined meas+reset idle `2p` once/round)

| Code | Blocks (`Z+X`) | Block Fails | $\epsilon_L$ | 95% Wilson CI | Err Gain | **$(Q_{\mathrm{tot}}/k)\epsilon_L$** | **$(Q_{\mathrm{tot}}/k)D_{\mathrm{CX}}\epsilon_L$** | Equal-Capacity 32-Rnd Failure Risk |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`MS-96`** (`37.33` q/log, D8) | `10,000` | `104` | `5.44e-5` | `[4.49, 6.60]e-5` | `1.00x` | `1.00x` | `1.00x` | `5.09%` (`30` log) / `6.08%` (`36` log) |
| **`K186`** (`14.47` q/log, D13) | `8,000` | `102` | **`1.34e-5`** | `[1.10, 1.62]e-5` | **`4.07x`** | **`10.51x`** | **`6.47x`** | **`1.28%`** (`434` vs `1,120` q; **-61.3%**) |
| **`K270`** (`26.25` q/log, D13) | `6,000` | `41` | **`8.93e-6`** | `[6.58, 12.1]e-6` | **`6.10x`** | **`8.67x`** | **`5.34x`** | **`0.68%`** (`630` vs `896` q; **-29.7%**) |
| **`K378`** (`24.50` q/log, D13) | `5,000` | `31` | **`5.40e-6`** | **`[3.80, 7.66]e-6`** | **`10.09x`** | **`15.37x`** | **`9.46x`** | **`0.62%`** (`882` vs `1,344` q; **-34.4%**, **`9.8x`** lower risk!) |

### B) High-Statistics `SD6` & Strict `SI1000-2x` ($R = 32, W = 2$)

- **`SI1000-2x`, $p = 2\times 10^{-3}$** (`20k`/`20k`/`12k`/`10k` blocks): `MS-96` `9.19e-5` vs. **`K186`** `3.45e-5` (`2.67x` err, **`6.88x`** $(Q_{\mathrm{tot}}/k)\epsilon_L$), **`K270`** `1.76e-5` (`5.23x` err, **`7.44x`**), **`K378`** `1.33e-5` (`6.92x` err, **`10.54x`**).
- **`SI1000-2x`, $p = 10^{-3}$** (`12k`/`12k`/`8k` blocks): `MS-96` `1.74e-6` vs. **`K186`** **`3.47e-7`** (`[1.35, 8.93]e-7`, strictly sub-$10^{-6}$!) and **`K270`** **`0 / 8,000`** (`[0, 6.25e-7]`, strictly sub-$10^{-6}$!).
- **`SD6`, $p = 2\times 10^{-3}$** (`20k`/`20k`/`12k`/`10k` blocks): `MS-96` `1.46e-5` vs. **`K186`** `1.42e-5` (`2.65x` $(Q_{\mathrm{tot}}/k)\epsilon_L$), **`K270`** `5.76e-6` (`2.53x` err, `3.60x`), **`K378`** `5.40e-6` (`2.71x` err, `4.12x`).

### C) $2\times 2$ Factorial Physical-Mechanism Ablation (`data/factorial_ablation_v02.json`, $R = 16, W = 2, p = 2\times 10^{-3}$)

Compiled Stim circuit accounting shows Depth-13 incurs **`6.33` gate-cycle idling events per data qubit** (`1.00` data-idle + `4.00` ancilla-idle/ancilla) versus **`2.67`** in Depth-8 `MS-96` (`0.00` data-idle + `2.00` ancilla-idle/ancilla) — a **`2.37x`** higher idling exposure. Isolating every channel independently (`8k/6k/4k` blocks):

| Arm | $(p_{\mathrm{meas}}, p_{\mathrm{idle}}, p_{\mathrm{rst}}, p_{\mathrm{idle,meas}})$ | `MS-96` $\epsilon_L$ | `K186` $\epsilon_L$ (Gain) | `K270` $\epsilon_L$ (Gain) |
| :--- | :---: | :---: | :---: | :---: |
| **A: `SD6`** | $(p, p, p, 0)$ | `1.82e-5` | `8.70e-6` (`2.10x`) | `9.78e-6` (`1.86x`) |
| **B: Meas only** | $(5p, p, p, 0)$ | `4.70e-5` | `3.29e-5` (`1.43x`) | `2.09e-5` (`2.25x`) |
| **C: Idle only** | $(p, p/10, p, 0)$ | `6.51e-6` | **`1.04e-6` (`6.25x`)** | **`0 / 4,000` (CI $\le 2.50\times 10^{-6}$)** |
| **D: Meas + Idle** | $(5p, p/10, p, 0)$ | `1.95e-5` | **`3.48e-6` (`5.63x`)** | **`1.30e-6` (`15.01x`)** |
| **E: Full `SI1000-1x`** | $(5p, p/10, 2p, 2p)$ | `6.14e-5` | **`1.67e-5` (`3.67x`)** | **`1.11e-5` (`5.53x`)** |
| **F: Readout only** | $(p, p, p, 2p)$ | `2.61e-5` | `2.44e-5` (`1.07x`) | `1.70e-5` (`1.54x`) |

Only suppressing gate-cycle idling ($p_{\mathrm{idle}}: p \to p/10$, Arms C & D) triggers the full expansion of the advantage over `MS-96`, unambiguously establishing gate-idling suppression as the causal driver.

---

## 3. Reproducible Verification

```bash
pip install -e ".[dev]"
python -m pytest -v tests/test_trinomial_suite.py
python scripts/verify_all_certificates.py
```

All raw datasets, exact certificates, and serialized witnesses live in [`data/`](data/). The camera-ready manuscript, 300-DPI figures, and arXiv bundle live in [`paper/`](paper/).

## License

Apache License 2.0. See [LICENSE](LICENSE).
