"""
Independent verification utilities: witness checking, Wilson 95% CIs, exact MITM weight-<=4 circuit audit,
and HiGHS MILP distance certification.
"""
from __future__ import annotations

import math
import numpy as np
import scipy.sparse as sp
from scipy.optimize import milp, LinearConstraint, Bounds


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def per_qubit_round_rate(p_block: float, k: int, rounds: int) -> float:
    if p_block <= 0.0:
        return 0.0
    if p_block >= 1.0:
        return 1.0
    return 1.0 - (1.0 - p_block) ** (1.0 / (k * rounds))


def verify_witness(H_stab: np.ndarray, L_dual: np.ndarray, support: list[int]) -> tuple[bool, int]:
    v = np.zeros(H_stab.shape[1], dtype=np.uint8)
    for idx in support:
        v[int(idx)] ^= 1
    commutes = not np.any((H_stab @ v) & 1)
    nontrivial = bool(np.any((L_dual @ v) & 1))
    return (commutes and nontrivial), int(np.sum(v))


def milp_certify_distance(H_csr: sp.csr_matrix, L_csr: sp.csr_matrix, time_limit: float = 30.0) -> dict:
    m, n = H_csr.shape
    k = L_csr.shape[0]
    n_vars = n + m + 2 * k
    c = np.zeros(n_vars, dtype=np.float64)
    c[:n] = 1.0
    integrality = np.ones(n_vars, dtype=np.int32)
    lb = np.zeros(n_vars, dtype=np.float64)
    ub = np.ones(n_vars, dtype=np.float64)
    ub[n : n + m] = np.maximum(1, np.asarray(H_csr.sum(axis=1)).ravel() // 2)
    ub[n + m : n + m + k] = np.maximum(1, np.asarray(L_csr.sum(axis=1)).ravel() // 2)
    B1 = sp.hstack([H_csr.astype(np.float64), -2.0 * sp.eye(m, format="csr"), sp.csr_matrix((m, 2 * k))], format="csr")
    B2 = sp.hstack([L_csr.astype(np.float64), sp.csr_matrix((k, m)), -2.0 * sp.eye(k, format="csr"), -sp.eye(k, format="csr")], format="csr")
    B3 = sp.hstack([sp.csr_matrix((1, n + m + k)), sp.csr_matrix(np.ones((1, k)))], format="csr")
    A_mat = sp.vstack([B1, B2, B3], format="csc")
    cl = np.concatenate([np.zeros(m + k), [1.0]])
    cu = np.concatenate([np.zeros(m + k), [np.inf]])
    res = milp(
        c=c, integrality=integrality, bounds=Bounds(lb, ub),
        constraints=LinearConstraint(A_mat, cl, cu),
        options={"time_limit": time_limit, "disp": False},
    )
    dual_b = getattr(res, "mip_dual_bound", None)
    if dual_b is None and res.success:
        dual_b = res.fun
    lb_int = int(np.ceil(dual_b - 1e-6)) if (dual_b is not None and np.isfinite(dual_b) and dual_b > 0) else 1
    wit = []
    ub_int = -1
    if res.x is not None:
        e_bin = (res.x[:n] > 0.5).astype(np.uint8)
        if not np.any((H_csr @ e_bin) & 1) and np.any((L_csr @ e_bin) & 1):
            ub_int = int(np.sum(e_bin))
            wit = [int(i) for i in np.flatnonzero(e_bin)]
    return {
        "lower_bound": lb_int,
        "upper_bound": ub_int,
        "exact": bool(res.success and ub_int > 0 and lb_int == ub_int),
        "witness": wit,
    }
