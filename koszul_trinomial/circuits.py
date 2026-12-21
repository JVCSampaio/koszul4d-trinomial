"""
Universal Depth-13 Interleaved Syndrome Extraction & 30-Logical Escape Circuits for 4D Trinomial Koszul Codes.
Supports unified SD6, SI1000-1x (Gidney standard combined meas/reset idle), SI1000-2x (separate reset & meas idle),
and parametrized p_meas ablation channels with 100% identical noise application across all compared codes.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import stim

from .codes import SECTORS_4D, gf2_rank, gf2_rref, gf2_nullspace, gf2_rowspace_intersection

# Universal Depth-13 interleaved CX schedule (6 sectors x 12 incident trinomial terms, values in 0..12)
# Valid for EVERY 4D trinomial Koszul code regardless of L!
DEPTH13_UNIVERSAL_SCHEDULE = np.array([
    [3, 6, 8, 11, 2, 5, 1, 12, 0, 4, 7, 10],
    [10, 7, 2, 9, 1, 3, 6, 11, 4, 12, 8, 5],
    [9, 0, 11, 7, 5, 6, 1, 2, 12, 3, 8, 4],
    [10, 8, 3, 0, 5, 6, 2, 12, 7, 1, 11, 9],
    [12, 0, 9, 8, 4, 10, 3, 1, 11, 6, 7, 5],
    [7, 2, 4, 12, 11, 0, 9, 6, 5, 3, 10, 8],
], dtype=np.int32)


def _sector_specs() -> list[list[tuple[str, int, int, int]]]:
    specs_all = []
    for pi, (a, b) in enumerate(SECTORS_4D):
        c_idx, d_idx = [x for x in range(4) if x not in (a, b)]
        specs = (
            [("Z", a, b, t) for t in range(3)]
            + [("Z", b, a, t) for t in range(3)]
            + [("X", c_idx, d_idx, t) for t in range(3)]
            + [("X", d_idx, c_idx, t) for t in range(3)]
        )
        specs_all.append(specs)
    return specs_all


def build_depth13_cx_layers(L: int, polys: list[tuple[int, int, int]], sched: np.ndarray = DEPTH13_UNIVERSAL_SCHEDULE) -> list[list[int]]:
    n_data, n_anc = 6 * L, 4 * L
    z_off, x_off = n_data, n_data + n_anc
    D = int(sched.max()) + 1
    cx_layers: list[list[int]] = [[] for _ in range(D)]
    specs_all = _sector_specs()
    for pi in range(6):
        for sl, (kind, chk, partner, t_idx) in enumerate(specs_all[pi]):
            tk = int(sched[pi, sl])
            s_val = polys[partner][t_idx]
            for u in range(L):
                anc_l = chk * L + u
                if kind == "Z":
                    dq = pi * L + ((u + s_val) % L)
                    cx_layers[tk].extend([dq, z_off + anc_l])
                else:
                    dq = pi * L + ((u - s_val) % L)
                    cx_layers[tk].extend([x_off + anc_l, dq])
    return cx_layers


def noise_params_for_model(model: str, p: float) -> dict[str, float]:
    if model == "SD6":
        return {"p_2q": p, "p_idle": p, "p_rst": p, "p_meas": p, "p_idle_rst": 0.0, "p_idle_meas": 0.0}
    if model == "SI1000-1x":
        return {"p_2q": p, "p_idle": p / 10.0, "p_rst": 2.0 * p, "p_meas": 5.0 * p, "p_idle_rst": 0.0, "p_idle_meas": 2.0 * p}
    if model == "SI1000-2x":
        return {"p_2q": p, "p_idle": p / 10.0, "p_rst": 2.0 * p, "p_meas": 5.0 * p, "p_idle_rst": 2.0 * p, "p_idle_meas": 2.0 * p}
    raise ValueError(f"Unknown noise model: {model}")


def build_trinomial_depth13_circuit(
    code: dict,
    basis: str,
    rounds: int,
    p: float,
    noise_model: str = "SD6",
    custom_noise: dict[str, float] | None = None,
) -> tuple[stim.Circuit, list[list[int]]]:
    """Builds a Stim 1.16 Depth-13 memory circuit for any 4D trinomial Koszul code."""
    L = code["L"]
    k = code["k"]
    n_data, n_anc = 6 * L, 4 * L
    z_off, x_off = n_data, n_data + n_anc
    all_data = list(range(n_data))
    z_ancs = list(range(z_off, z_off + n_anc))
    x_ancs = list(range(x_off, x_off + n_anc))
    all_ancs = z_ancs + x_ancs
    cx_layers = build_depth13_cx_layers(L, code["polys"])

    np_cfg = custom_noise if custom_noise is not None else noise_params_for_model(noise_model, p)
    p_2q = np_cfg["p_2q"]
    p_idle = np_cfg["p_idle"]
    p_rst = np_cfg["p_rst"]
    p_meas = np_cfg["p_meas"]
    p_idle_rst = np_cfg["p_idle_rst"]
    p_idle_meas = np_cfg["p_idle_meas"]

    c = stim.Circuit()
    c.append("R" if basis == "Z" else "RX", all_data)
    if p_rst > 0.0:
        c.append("X_ERROR" if basis == "Z" else "Z_ERROR", all_data, p_rst)
    c.append("TICK")

    rc = dc = 0
    z_recs, x_recs = [], []
    round_dets: list[list[int]] = []
    for r in range(rounds):
        c.append("R", z_ancs)
        c.append("RX", x_ancs)
        if p_rst > 0.0:
            c.append("X_ERROR", z_ancs, p_rst)
            c.append("Z_ERROR", x_ancs, p_rst)
        if p_idle_rst > 0.0:
            c.append("DEPOLARIZE1", all_data, p_idle_rst)
        c.append("TICK")

        for cx in cx_layers:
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
        c.append("M", z_ancs)
        zr = list(range(rc, rc + n_anc))
        rc += n_anc
        z_recs.append(zr)
        c.append("MX", x_ancs)
        xr = list(range(rc, rc + n_anc))
        rc += n_anc
        x_recs.append(xr)
        c.append("TICK")

        meas = zr if basis == "Z" else xr
        rd = []
        if r == 0:
            for j in range(n_anc):
                c.append("DETECTOR", [stim.target_rec(meas[j] - rc)], (j, r))
                rd.append(dc)
                dc += 1
        else:
            prev = z_recs[r - 1] if basis == "Z" else x_recs[r - 1]
            for j in range(n_anc):
                c.append("DETECTOR", [stim.target_rec(meas[j] - rc), stim.target_rec(prev[j] - rc)], (j, r))
                rd.append(dc)
                dc += 1
        round_dets.append(rd)

    c.append("M" if basis == "Z" else "MX", all_data)
    dr = list(range(rc, rc + n_data))
    rc += n_data
    Hf = code["H_Z"] if basis == "Z" else code["H_X"]
    lm = z_recs[-1] if basis == "Z" else x_recs[-1]
    rd_fin = []
    for j in range(n_anc):
        targs = [stim.target_rec(lm[j] - rc)] + [stim.target_rec(dr[int(dq)] - rc) for dq in np.flatnonzero(Hf[j])]
        c.append("DETECTOR", targs, (j, rounds))
        rd_fin.append(dc)
        dc += 1
    round_dets.append(rd_fin)

    L_obs = code["L_Z"] if basis == "Z" else code["L_X"]
    for ki in range(k):
        c.append("OBSERVABLE_INCLUDE", [stim.target_rec(dr[int(dq)] - rc) for dq in np.flatnonzero(L_obs[ki])], ki)
    return c, round_dets


def build_k186_escape30_circuit(code_k186: dict, root: dict, basis: str, rounds: int, p: float) -> tuple[stim.Circuit, list[int]]:
    """Builds the 30-logical single-shot in-place escape circuit 6 x [[31,5,6*/7*]] -> K186 [[186,30,9*]] Depth-13."""
    H_X, H_Z = code_k186["H_X"], code_k186["H_Z"]
    Hcx, Hcz, Lxs, Lzs = root["H_cx"], root["H_cz"], root["L_x"], root["L_z"]
    H_S_X = sp.block_diag([sp.csr_matrix(Hcx)] * 6).toarray().astype(np.uint8)
    H_S_Z = sp.block_diag([sp.csr_matrix(Hcz)] * 6).toarray().astype(np.uint8)

    ker_both_Z = gf2_nullspace(np.vstack([H_Z, H_S_Z]))
    ker_both_X = gf2_nullspace(np.vstack([H_X, H_S_X]))
    HSX_HX_b, _ = gf2_rref(np.vstack([H_S_X, H_X]))
    HSZ_HZ_b, _ = gf2_rref(np.vstack([H_S_Z, H_Z]))
    Lx_sh = []
    cur = HSX_HX_b.copy()
    for row in ker_both_Z:
        cand = np.vstack([cur, row[None, :]])
        if gf2_rank(cand) > cur.shape[0]:
            Lx_sh.append(row)
            cur = cand
    Lz_sh = []
    cur = HSZ_HZ_b.copy()
    for row in ker_both_X:
        cand = np.vstack([cur, row[None, :]])
        if gf2_rank(cand) > cur.shape[0]:
            Lz_sh.append(row)
            cur = cand
    Lx_sh = np.array(Lx_sh, dtype=np.uint8)
    Lz_sh = np.array(Lz_sh, dtype=np.uint8)
    assert gf2_rank((Lx_sh @ Lz_sh.T) & 1) == 30

    inter = gf2_rowspace_intersection(H_Z, H_S_Z) if basis == "Z" else gf2_rowspace_intersection(H_X, H_S_X)
    H_t = H_Z if basis == "Z" else H_X
    Ht = H_t.T.copy()
    n_q, m_c = Ht.shape
    D_r1 = np.zeros((inter.shape[0], m_c), dtype=np.uint8)
    for ri in range(inter.shape[0]):
        aug = np.hstack([Ht, inter[ri : ri + 1].T])
        rr = 0
        pivs = []
        for cc in range(m_c):
            pv = -1
            for r0 in range(rr, n_q):
                if aug[r0, cc]:
                    pv = r0
                    break
            if pv == -1:
                continue
            if pv != rr:
                aug[[rr, pv]] = aug[[pv, rr]]
            nz = np.flatnonzero(aug[:, cc])
            for r0 in nz:
                if r0 != rr:
                    aug[r0] ^= aug[rr]
            pivs.append((rr, cc))
            rr += 1
        sol = np.zeros(m_c, dtype=np.uint8)
        for r0, cc in pivs:
            sol[cc] = aug[r0, m_c]
        D_r1[ri] = sol

    # Build ideal single-block prep for [[31, 5]] via Stim Tableau
    stabs = []
    for row in Hcx:
        stabs.append(stim.PauliString("+" + "".join("X" if b else "_" for b in row)))
    for row in Hcz:
        stabs.append(stim.PauliString("+" + "".join("Z" if b else "_" for b in row)))
    L_init = Lzs if basis == "Z" else Lxs
    pchar = "Z" if basis == "Z" else "X"
    for row in L_init:
        stabs.append(stim.PauliString("+" + "".join(pchar if b else "_" for b in row)))
    blk = stim.Tableau.from_stabilizers(stabs).to_circuit(method="elimination")

    n_data, n_anc = 186, 124
    z_off, x_off = 186, 310
    all_data = list(range(n_data))
    z_ancs = list(range(z_off, z_off + n_anc))
    x_ancs = list(range(x_off, x_off + n_anc))
    all_ancs = z_ancs + x_ancs
    cx_layers = build_depth13_cx_layers(31, code_k186["polys"])

    c = stim.Circuit()
    c.append("R", all_data)
    for sec in range(6):
        off = sec * 31
        for inst in blk:
            c.append(inst.name, [t.value + off for t in inst.targets_copy()])
    if p > 0.0:
        c.append("DEPOLARIZE1", all_data, p)
    c.append("TICK")

    rc = dc = 0
    z_recs, x_recs = [], []
    act: list[int] = []
    for r in range(rounds):
        c.append("R", z_ancs)
        c.append("RX", x_ancs)
        if p > 0.0:
            c.append("X_ERROR", z_ancs, p)
            c.append("Z_ERROR", x_ancs, p)
        c.append("TICK")
        for cx in cx_layers:
            c.append("CX", cx)
            if p > 0.0:
                c.append("DEPOLARIZE2", cx, p)
                busy = set(cx)
                id_d = [q for q in all_data if q not in busy]
                id_a = [a for a in all_ancs if a not in busy]
                if id_d:
                    c.append("DEPOLARIZE1", id_d, p)
                if id_a:
                    c.append("DEPOLARIZE1", id_a, p)
            c.append("TICK")
        if p > 0.0:
            c.append("X_ERROR", z_ancs, p)
            c.append("Z_ERROR", x_ancs, p)
        c.append("M", z_ancs)
        zr = list(range(rc, rc + n_anc))
        rc += n_anc
        z_recs.append(zr)
        c.append("MX", x_ancs)
        xr = list(range(rc, rc + n_anc))
        rc += n_anc
        x_recs.append(xr)
        c.append("TICK")
        meas = zr if basis == "Z" else xr
        if r == 0:
            for row in D_r1:
                c.append("DETECTOR", [stim.target_rec(meas[int(j)] - rc) for j in np.flatnonzero(row)])
                act.append(dc)
                dc += 1
        else:
            prev = z_recs[r - 1] if basis == "Z" else x_recs[r - 1]
            for j in range(n_anc):
                c.append("DETECTOR", [stim.target_rec(meas[j] - rc), stim.target_rec(prev[j] - rc)])
                act.append(dc)
                dc += 1

    c.append("M" if basis == "Z" else "MX", all_data)
    dr = list(range(rc, rc + n_data))
    rc += n_data
    lm = z_recs[-1] if basis == "Z" else x_recs[-1]
    for j in range(n_anc):
        c.append("DETECTOR", [stim.target_rec(lm[j] - rc)] + [stim.target_rec(dr[int(dq)] - rc) for dq in np.flatnonzero(H_t[j])])
        act.append(dc)
        dc += 1
    L_obs = Lz_sh if basis == "Z" else Lx_sh
    for ki in range(30):
        c.append("OBSERVABLE_INCLUDE", [stim.target_rec(dr[int(dq)] - rc) for dq in np.flatnonzero(L_obs[ki])], ki)
    return c, act
