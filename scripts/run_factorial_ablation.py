"""
v0.2.0 Exact 2x2 Factorial Physical-Mechanism Ablation (A, B, C, D + E)
=======================================================================
Isolates the exact causal effects of:
  - Measurement error (p_meas: p vs 5p)
  - Gate-cycle idling suppression (p_idle: p vs p/10)
  - Full SI1000-1x (adding p_rst = 2p and resonator-readout data idling p_idle_meas = 2p)
under identical sustained R=16, W=2 sliding-window streaming (0.00% OSD, Simd8RelayDecimDecoder,
bilateral Z + X) at p = 2e-3 across MS-96, K186, K270, and K378.

Arms:
  A (SD6 baseline):            p_meas=p,  p_idle=p,    p_rst=p,  p_idle_meas=0
  B (Elevated meas only):      p_meas=5p, p_idle=p,    p_rst=p,  p_idle_meas=0
  C (Suppressed idle only):    p_meas=p,  p_idle=p/10, p_rst=p,  p_idle_meas=0
  D (Both meas=5p & idle=p/10):p_meas=5p, p_idle=p/10, p_rst=p,  p_idle_meas=0
  E (Full SI1000-1x Gidney):   p_meas=5p, p_idle=p/10, p_rst=2p, p_idle_meas=2p
"""
from __future__ import annotations

import json
import math
import pathlib
import sys
import time
import numpy as np
import stim

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, r"C:\Users\John\Downloads\koszul4d-singleshot-escape")
sys.path.insert(0, r"C:\Users\John\Downloads\koszul4d-qec\python")

from koszul_trinomial.codes import build_trinomial_4d_koszul
from koszul_trinomial.circuits import build_trinomial_depth13_circuit
from koszul_escape.circuits import extract_active_sector_dem
from koszul_escape.decoders import wilson_ci
from koszul4d_qec.codes import build_ms_4d_hadamard_96_6_8
from koszul4d_qec.decoder import Simd8RelayDecimDecoder, sparse_xor_accum, per_qubit_round_rate
from scripts.run_v02_sota_upgrades import build_ms96_sd6_depth8_with_rounds


def build_ms96_custom_circuit(basis: str, rounds: int, cfg: dict[str, float], ms_cache: dict) -> tuple[stim.Circuit, list[list[int]]]:
    code_ms, Lx_ms, Lz_ms, cx_ms = ms_cache["code"], ms_cache["Lx"], ms_cache["Lz"], ms_cache["cx"]
    n_data, n_anc, k = 96, 64, 6
    Hf = code_ms.Hz if basis == "Z" else code_ms.Hx
    L_obs = Lz_ms if basis == "Z" else Lx_ms
    z_off, x_off = n_data, n_data + n_anc
    all_data = list(range(n_data))
    z_ancs = list(range(z_off, z_off + n_anc))
    x_ancs = list(range(x_off, x_off + n_anc))
    all_ancs = z_ancs + x_ancs

    p_2q, p_idle, p_rst, p_meas = cfg["p_2q"], cfg["p_idle"], cfg["p_rst"], cfg["p_meas"]
    p_idle_rst, p_idle_meas = cfg["p_idle_rst"], cfg["p_idle_meas"]

    c = stim.Circuit()
    c.append("R" if basis == "Z" else "RX", all_data)
    if p_rst > 0.0:
        c.append("X_ERROR" if basis == "Z" else "Z_ERROR", all_data, p_rst)
    c.append("TICK")

    rc = dc = 0
    z_recs, x_recs, round_dets = [], [], []
    for r in range(rounds):
        c.append("R", z_ancs)
        c.append("RX", x_ancs)
        if p_rst > 0.0:
            c.append("X_ERROR", z_ancs, p_rst)
            c.append("Z_ERROR", x_ancs, p_rst)
        if p_idle_rst > 0.0:
            c.append("DEPOLARIZE1", all_data, p_idle_rst)
        c.append("TICK")
        for cx in cx_ms:
            c.append("CX", cx)
            if p_2q > 0.0:
                c.append("DEPOLARIZE2", cx, p_2q)
            if p_idle > 0.0:
                busy = set(cx)
                id_d = [q for q in all_data if q not in busy]
                id_a = [a for a in all_ancs if a not in busy]
                if id_d:
                    c.append("DEPOLARIZE1", id_d, p_idle)
                if id_a:
                    c.append("DEPOLARIZE1", id_a, p_idle)
            c.append("TICK")
        if p_meas > 0.0:
            c.append("X_ERROR", z_ancs, p_meas)
            c.append("Z_ERROR", x_ancs, p_meas)
        if p_idle_meas > 0.0:
            c.append("DEPOLARIZE1", all_data, p_idle_meas)
        c.append("M", z_ancs); zr = list(range(rc, rc + n_anc)); rc += n_anc; z_recs.append(zr)
        c.append("MX", x_ancs); xr = list(range(rc, rc + n_anc)); rc += n_anc; x_recs.append(xr)
        c.append("TICK")
        meas = zr if basis == "Z" else xr
        rd = []
        if r == 0:
            for j in range(n_anc):
                c.append("DETECTOR", [stim.target_rec(meas[j] - rc)], (j, r))
                rd.append(dc); dc += 1
        else:
            prev = z_recs[r - 1] if basis == "Z" else x_recs[r - 1]
            for j in range(n_anc):
                c.append("DETECTOR", [stim.target_rec(meas[j] - rc), stim.target_rec(prev[j] - rc)], (j, r))
                rd.append(dc); dc += 1
        round_dets.append(rd)

    c.append("M" if basis == "Z" else "MX", all_data)
    dr = list(range(rc, rc + n_data)); rc += n_data
    lm = z_recs[-1] if basis == "Z" else x_recs[-1]
    rd_fin = []
    for j in range(n_anc):
        c.append("DETECTOR", [stim.target_rec(lm[j] - rc)] + [stim.target_rec(dr[int(dq)] - rc) for dq in np.flatnonzero(Hf[j])], (j, rounds))
        rd_fin.append(dc); dc += 1
    round_dets.append(rd_fin)
    for ki in range(k):
        c.append("OBSERVABLE_INCLUDE", [stim.target_rec(dr[int(dq)] - rc) for dq in np.flatnonzero(L_obs[ki])], ki)
    return c, round_dets


def run_streaming_w2(circ: stim.Circuit, round_dets: list[list[int]], R: int, p: float, shots: int, seed: int, W: int = 2):
    active_dets = [d for rd in round_dets for d in rd]
    det_rounds = np.array([r for r, rd in enumerate(round_dets) for _ in rd], dtype=np.int32)
    dem = circ.detector_error_model(decompose_errors=False)
    H_csr, L_csr, p_dem, undet = extract_active_sector_dem(dem, active_dets)
    assert undet == 0.0
    H_dem = H_csr.toarray().astype(np.uint8)
    L_dem = L_csr.toarray().astype(np.uint8)

    dets_all, obs = circ.compile_detector_sampler(seed=seed).sample(shots=shots, separate_observables=True)
    syn_cur = np.ascontiguousarray(dets_all[:, active_dets], dtype=np.uint8)
    obs_u8 = np.ascontiguousarray(obs, dtype=np.uint8)

    n_det, n_faults = H_dem.shape
    col_min_r = np.array([int(np.min(det_rounds[H_dem[:, j] == 1])) for j in range(n_faults)], dtype=np.int32)
    n_steps = max(1, R - W + 2)
    pred_obs = np.zeros_like(obs_u8, dtype=np.uint8)
    committed = np.zeros(n_faults, dtype=bool)

    for r in range(n_steps):
        is_last = (r == n_steps - 1)
        r_end = R if is_last else (r + W - 1)
        win_dets = np.nonzero((det_rounds >= r) & (det_rounds <= r_end))[0]
        touch = np.any(H_dem[win_dets, :] == 1, axis=0) & (~committed)
        win_cols = np.nonzero(touch)[0]
        if len(win_cols) == 0:
            continue
        comm_mask = np.ones(len(win_cols), dtype=bool) if is_last else (col_min_r[win_cols] == r)
        H_raw = H_dem[np.ix_(win_dets, win_cols)]
        p_raw = p_dem[win_cols]

        if not is_last:
            comm_idx = np.nonzero(comm_mask)[0]
            buf_idx = np.nonzero(~comm_mask)[0]
            buf_map: dict[bytes, float] = {}
            buf_vecs = []
            for bi in buf_idx:
                cv = H_raw[:, bi]
                kb = cv.tobytes()
                pe = float(p_raw[bi])
                if kb in buf_map:
                    p0 = buf_map[kb]
                    buf_map[kb] = p0 * (1.0 - pe) + pe * (1.0 - p0)
                else:
                    buf_vecs.append(cv)
                    buf_map[kb] = pe
            if buf_vecs:
                H_buf = np.column_stack(buf_vecs).astype(np.uint8)
                p_buf = np.array([buf_map[v.tobytes()] for v in buf_vecs], dtype=np.float64)
                H_win = np.hstack([H_raw[:, comm_idx], H_buf])
                p_win = np.concatenate([p_raw[comm_idx], p_buf])
            else:
                H_win, p_win = H_raw[:, comm_idx], p_raw[comm_idx]
            comm_local = np.arange(len(comm_idx))
            comm_global = win_cols[comm_idx]
        else:
            H_win, p_win = H_raw, p_raw
            comm_local = np.nonzero(comm_mask)[0]
            comm_global = win_cols[comm_local]

        llr_win = np.log((1.0 - np.clip(p_win, 1e-12, 0.499999)) / np.clip(p_win, 1e-12, 0.499999)).astype(np.float32)
        dec = Simd8RelayDecimDecoder(H_win, wave1_iter=18, wave2_iter=18, decim1_iter=14, decim2_iter=14)
        syn_w = np.ascontiguousarray(syn_cur[:, win_dets])
        res = dec.decode_batch(syn_w, p_scalar=p, llr_vec=llr_win, num_threads=12, measure_latencies=False)

        committed[comm_global] = True
        if len(comm_global) > 0:
            e_comm = np.ascontiguousarray(res["e_hat"][:, comm_local])
            sparse_xor_accum(e_comm, H_dem[:, comm_global], syn_cur)
            sparse_xor_accum(e_comm, L_dem[:, comm_global], pred_obs)

    err = (pred_obs != obs_u8)
    return int(np.sum(np.any(err, axis=1)))


def main():
    t0 = time.perf_counter()
    print("=== v0.2.0 EXACT 2x2 FACTORIAL PHYSICAL-MECHANISM ABLATION (R=16, W=2, p=2e-3, 0% OSD) ===", flush=True)

    # Prepare MS-96 cache & trinomial codes
    from koszul_trinomial.codes import extract_symplectic_logicals
    code_ms = build_ms_4d_hadamard_96_6_8()
    Lx_ms, Lz_ms = extract_symplectic_logicals(code_ms.Hx, code_ms.Hz)
    c0, _, _ = build_ms96_sd6_depth8_with_rounds("Z", 1, 0.0)
    cx_ms = [[t.value for t in inst.targets_copy()] for inst in c0 if inst.name == "CX"]
    assert len(cx_ms) == 8
    ms_cache = {"code": code_ms, "Lx": Lx_ms, "Lz": Lz_ms, "cx": cx_ms}

    tr_codes = {name: build_trinomial_4d_koszul(name) for name in ("K186", "K270")}

    p = 2e-3
    R = 16
    arms = [
        ("A_SD6",        {"p_2q": p, "p_meas": p,     "p_idle": p,      "p_rst": p,     "p_idle_rst": 0.0, "p_idle_meas": 0.0}),
        ("B_Meas5p",     {"p_2q": p, "p_meas": 5 * p, "p_idle": p,      "p_rst": p,     "p_idle_rst": 0.0, "p_idle_meas": 0.0}),
        ("C_IdleP10",    {"p_2q": p, "p_meas": p,     "p_idle": p / 10, "p_rst": p,     "p_idle_rst": 0.0, "p_idle_meas": 0.0}),
        ("D_Meas5pIdle", {"p_2q": p, "p_meas": 5 * p, "p_idle": p / 10, "p_rst": p,     "p_idle_rst": 0.0, "p_idle_meas": 0.0}),
        ("E_SI1000_1x",  {"p_2q": p, "p_meas": 5 * p, "p_idle": p / 10, "p_rst": 2 * p, "p_idle_rst": 0.0, "p_idle_meas": 2 * p}),
        ("F_Readout2p",  {"p_2q": p, "p_meas": p,     "p_idle": p,      "p_rst": p,     "p_idle_rst": 0.0, "p_idle_meas": 2 * p}),
    ]

    targets = [
        ("MS-96", 4000, 6,  224 / 6),
        ("K186",  3000, 30, 434 / 30),
        ("K270",  2000, 24, 630 / 24),
    ]

    results = {"p": p, "R": R, "W": 2, "arms": {}}
    for ai, (arm_name, cfg) in enumerate(arms):
        results["arms"][arm_name] = {"config": cfg, "codes": {}}
        ms_eps = None
        print(f"\n--- Arm {arm_name}: meas={cfg['p_meas']/p:.1f}p, idle={cfg['p_idle']/p:.2f}p, rst={cfg['p_rst']/p:.1f}p, idle_meas={cfg['p_idle_meas']/p:.1f}p ---", flush=True)
        for cname, n_pb, k, qk in targets:
            tot_bf = 0
            for bi, b in enumerate(("Z", "X")):
                if cname == "MS-96":
                    circ, rds = build_ms96_custom_circuit(b, R, cfg, ms_cache)
                else:
                    circ, rds = build_trinomial_depth13_circuit(tr_codes[cname], b, R, p, custom_noise=cfg)
                bf = run_streaming_w2(circ, rds, R=R, p=p, shots=n_pb, seed=61000 + ai * 100 + bi, W=2)
                tot_bf += bf
            N = 2 * n_pb
            eps = per_qubit_round_rate(tot_bf / N, k, R)
            ci = [per_qubit_round_rate(v, k, R) for v in wilson_ci(tot_bf, N)]
            if cname == "MS-96":
                ms_eps = eps
            g_err = ms_eps / max(eps, 1e-12)
            g_qk_err = ((224 / 6) * ms_eps) / max(qk * eps, 1e-12)
            results["arms"][arm_name]["codes"][cname] = {
                "N": N,
                "blk_fails": tot_bf,
                "eps_L": eps,
                "ci95": ci,
                "gain_err": g_err,
                "gain_qk_err": g_qk_err,
            }
            print(
                f"  {cname:<5} (N={N:5,}): fails={tot_bf:4d} | eps_L={eps:.2e} [{ci[0]:.2e}, {ci[1]:.2e}] | "
                f"err_gain={g_err:5.2f}x | (Q/k)*err_gain={g_qk_err:5.2f}x",
                flush=True,
            )

    out_path = ROOT / "data" / "factorial_ablation_v02.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\n[SAVED] {out_path} in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
