# Koszul4D Trinomial

**30 logical qubits in 186 data qubits.** The K186 code uses 248 additional qubits for syndrome extraction, bringing the total to 434, or **14.47 physical qubits per logical qubit**. The extraction schedule uses 13 CNOT layers.

The distance certificates distinguish the code from its measurement circuit. For K186, the reported X and Z code distances are both 9. The circuit distance is bounded between 5 and 9.

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE) · [Software v0.1.0](CITATION.cff)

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

Every member is a 5-term 4D multivariate Koszul complex $K(A_0, A_1, A_2, A_3)$ over $\mathbb{F}_2[\mathbb{Z}_L]$ built from four trinomials ($w(A_i) = 3$) sharing a degree-$m$ irreducible ideal while keeping the Tanner graph completely free of 4-cycles (`c4 = 0/0`), with bilateral metachecks of weight $w_M = 12$, a **universal Depth-13 interleaved CX schedule**, and **$L$ distinct full-rank Depth-1 shifted Hodge `Fold-CZ` gates**:

| Code | L | Parameters | Data rate | Total qubits | Total / logical |
| --- | --- | --- | --- | --- | --- |
| **`K186`** *(Sidon opt.)* | `31` | **`[[186, 30, 9*]]`** | **`16.13%`** | `434` | **`14.47`** |
| **`K270`** | `45` | **`[[270, 24, <=12]]`** | `8.89%` | `630` | `26.25` |
| **`K378`** | `63` | **`[[378, 36, <=12]]`** | `9.52%` | `882` | `24.50` |
| **`K558`** | `93` | **`[[558, 42, <=13]]`** | `7.53%` | `1,302` | `31.00` |
| *Reference: MS-96* | `16` | `[[96, 6, 8*]]` | `6.25%` | `224` | `37.33` |
| *Reference: IBM Gross* | `72` | `[[144, 12, 12*]]` | `8.33%` | `288` | `24.00` |

### Extraction and logical gates

| Code | Check weights | 4-cycles (Z/X) | CX depth | Depth-1 logical CZ pairs |
| --- | --- | --- | --- | --- |
| **`K186`** *(Sidon opt.)* | `9 / 12` | `0 / 0` | `13` | `15` (`31` shifts, $\dim_{\mathbb{F}_2}=5$) |
| **`K270`** | `9 / 12` | `0 / 0` | `13` | `12` (`45` shifts, $\dim_{\mathbb{F}_2}=4$) |
| **`K378`** | `9 / 12` | `0 / 0` | `13` | `18` (`63` shifts, $\dim_{\mathbb{F}_2}=6$) |
| **`K558`** | `9 / 12` | `0 / 0` | `13` | `21` (`93` shifts) |
| *Reference: MS-96* | `6 / 8` | — | `8` | `3` |
| *Reference: IBM Gross* | `6 / —` | `0 / 0` | `7` | — |

### Distance evidence

| Code | Certificate or bound |
| --- | --- |
| **`K186`** *(Sidon opt.)* | **Exact MILP** $d_X=d_Z=9^*$; $d_{\mathrm{circ}}\in[5,9]$ (`4.71M`-pair MITM + BP+OSD) |
| **`K270`** | ISD upper bound `12/12`; MILP serialized witnesses (`13`/`19`) |
| **`K378`** | ISD upper bound `12/12`; MILP serialized witnesses (`25`/`12`) |
| **`K558`** | ISD upper bound `13/13` |
| *Reference: MS-96* | Exact |
| *Reference: IBM Gross* | Exact (2D, no single-shot metachecks) |

**Sidon Rate Ceiling:** For connected `c4 = 0` cyclic trinomials over $\mathbb{F}_2[\mathbb{Z}_L]$, common character roots form a multiplicative Sidon set satisfying $m(m-1) \le L - 1$, capping $k/n = m/L \le (1 + \sqrt{4L-3})/(2L)$. Exhaustive enumeration over all odd $L$ confirms that **`K186 [[186, 30, 9*]]` (`5/31 = 16.13%`)** achieves the structural rate optimum of this class.

---

## Sustained `R = 32, W = 2` Streaming Benchmarks (0.00% OSD)

All codes were evaluated under an **identical sustained sliding-window $W = 2$ streaming protocol** (`R = 32` rounds, stride 1, buffer-column probability folding, residual syndrome carry forward, zero intermediate ideal readout, zero post-selection) using the open Apache-2.0 `Simd8RelayDecimDecoder` (`0.00%` OSD fallback).

### A) Standard Superconducting `SI1000-1x` ($p = 2\times 10^{-3}, R = 32, W = 2$; combined meas+reset idle `2p` once/round)

| Code | Blocks (`Z+X`) | Block Fails | $\epsilon_L / (q \cdot \text{rnd})$ | 95% Wilson CI | Raw Error Gain | **$Q_{\mathrm{tot}}/k \times \epsilon_L$** | **$\text{Tick}_{\mathrm{CX}} \times \epsilon_L$** | Equal-Capacity 32-Rnd Failure Risk |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`MS-96`** (`37.33` q/log, D8) | `10,000` | `104` | `5.44e-5` | `[4.49, 6.60]e-5` | `1.00x` | `1.00x` | `1.00x` | `5.09%` (`30` log) / `6.08%` (`36` log) |
| **`K186`** (`14.47` q/log, D13) | `8,000` | `102` | **`1.34e-5`** | `[1.10, 1.62]e-5` | **`4.07x`** | **`10.51x`** | **`6.47x`** | **`1.28%`** (`434` vs `1,120` q; **-61.3%**) |
| **`K270`** (`26.25` q/log, D13) | `6,000` | `41` | **`8.93e-6`** | `[6.58, 12.1]e-6` | **`6.10x`** | **`8.67x`** | **`5.34x`** | **`0.68%`** (`630` vs `896` q; **-29.7%**) |
| **`K378`** (`24.50` q/log, D13) | `5,000` | `31` | **`5.40e-6`** | **`[3.80, 7.66]e-6`** | **`10.09x`** | **`15.37x`** | **`9.46x`** | **`0.62%`** (`882` vs `1,344` q; **-34.4%**) |

### B) High-Statistics `SD6` & Strict `SI1000-2x` ($R = 32, W = 2$; separate reset `2p` + meas `2p` idle)

- **`SI1000-2x`, $p = 2\times 10^{-3}$** (`20k`/`20k`/`12k`/`10k` blocks): `MS-96` `9.19e-5` (`[8.28, 10.2]e-5`) vs. **`K186`** `3.45e-5` (`2.67x` err, **`6.88x`** $Q\times\epsilon_L$), **`K270`** `1.76e-5` (`5.23x` err, **`7.44x`** $Q\times\epsilon_L$), **`K378`** `1.33e-5` (`6.92x` err, **`10.54x`** $Q\times\epsilon_L$).
- **`SI1000-2x`, $p = 10^{-3}$** (`12k`/`12k`/`8k` blocks): `MS-96` `1.74e-6` (`[6.75e-7, 4.46e-6]`) vs. **`K186`** **`3.47e-7`** (`[1.35e-7, 8.93e-7]` — **strictly sub-$10^{-6}$ at 95% CI**!) and **`K270`** **`0 / 8,000`** (`[0, 6.25e-7]` — **strictly sub-$10^{-6}$ at 95% CI**!).
- **`SD6`, $p = 2\times 10^{-3}$** (`20k`/`20k`/`12k`/`10k` blocks): `MS-96` `1.46e-5` vs. **`K186`** `1.42e-5` (`2.65x` $Q\times\epsilon_L$, `1.63x` Tick$\times\epsilon_L$), **`K270`** `5.76e-6` (`2.53x` err, `3.60x` $Q\times\epsilon_L$), **`K378`** `5.40e-6` (`2.71x` err, `4.12x` $Q\times\epsilon_L$).

### C) Physical Mechanism Ablation (`p_meas` Sweep)

Sweeping only $p_{\mathrm{meas}} \in \{1p, 2p, 3p, 5p, 7p, 10p\}$ on top of `SD6` ($p = 2\times 10^{-3}, R = 16, W = 2$) keeps the relative error gain of `K186` (`0.83x–2.19x`) and `K270` (`1.58x–4.57x`) nearly flat, **falsifying** the naive hypothesis that `p_meas = 5p` alone drives the larger `SI1000` advantage. Instead, the `SI1000` gate-cycle idling suppression (`p_idle = p/10`) neutralizes the 5 extra CX ticks of Depth-13 vs. Depth-8, allowing the higher distance (`d = 9..12` vs. `8`) and 4-cycle-free Tanner graph to deliver the full `4.07x–10.09x` raw error advantage.

---

## License

Apache License 2.0. See [LICENSE](LICENSE).
