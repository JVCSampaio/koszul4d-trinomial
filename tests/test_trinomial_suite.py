"""Pytest suite for koszul4d-trinomial v0.2.0."""
from __future__ import annotations

import json
import math
import pathlib
import numpy as np
import pytest

from koszul_trinomial.codes import (
    TRINOMIAL_FAMILY,
    SECTORS_4D,
    build_trinomial_4d_koszul,
    verify_shifted_fold_cz_algebra,
    verify_sidon_rate_bound,
    build_k186_root_code_31_5,
)
from koszul_trinomial.circuits import (
    DEPTH13_UNIVERSAL_SCHEDULE,
    _sector_specs,
    build_trinomial_depth13_circuit,
    build_k186_escape30_circuit,
)
from koszul_trinomial.certs import verify_witness

ROOT = pathlib.Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("name", ["K186", "K270", "K378", "K558"])
def test_family_algebra_and_depth13(name: str):
    spec = TRINOMIAL_FAMILY[name]
    code = build_trinomial_4d_koszul(name)
    assert code["n"] == spec["n"]
    assert code["k"] == spec["k"]
    assert code["w_X"] == 9 and code["w_Z"] == 9
    assert code["w_MX"] == 12 and code["w_MZ"] == 12
    assert code["c4_X"] == 0 and code["c4_Z"] == 0
    assert code["connected"]
    assert all(math.gcd(p[1], math.gcd(p[2], code["L"])) == 1 for p in code["polys"])
    for b in ("Z", "X"):
        c0, _ = build_trinomial_depth13_circuit(code, b, rounds=2, p=0.0, noise_model="SD6")
        d0, o0 = c0.compile_detector_sampler().sample(8, separate_observables=True)
        assert not np.any(d0) and not np.any(o0)


def test_depth13_combinatorial_theorem():
    T = DEPTH13_UNIVERSAL_SCHEDULE
    specs_all = _sector_specs()
    for pi in range(6):
        assert len(set(T[pi].tolist())) == 12
    anc_ticks = {("Z", c): [] for c in range(4)}
    anc_ticks.update({("X", c): [] for c in range(4)})
    slot_lookup = {}
    for pi in range(6):
        for sl, (kind, chk, partner, t_idx) in enumerate(specs_all[pi]):
            tk = int(T[pi, sl])
            anc_ticks[(kind, chk)].append(tk)
            slot_lookup[(pi, kind, chk, partner, t_idx)] = tk
    for tks in anc_ticks.values():
        assert len(set(tks)) == 9
    n_pairs = 0
    for i in range(4):
        for j in range(4):
            if i == j:
                continue
            k_idx, l_idx = [x for x in range(4) if x not in (i, j)]
            pi1 = SECTORS_4D.index(tuple(sorted((i, k_idx))))
            pi2 = SECTORS_4D.index(tuple(sorted((i, l_idx))))
            for t1 in range(3):
                for t2 in range(3):
                    tz1 = slot_lookup[(pi1, "Z", i, k_idx, t1)]
                    tx1 = slot_lookup[(pi1, "X", j, l_idx, t2)]
                    tz2 = slot_lookup[(pi2, "Z", i, l_idx, t2)]
                    tx2 = slot_lookup[(pi2, "X", j, k_idx, t1)]
                    assert (tz1 < tx1) == (tz2 < tx2)
                    n_pairs += 1
    assert n_pairs == 108


def test_sidon_bound():
    s = verify_sidon_rate_bound(45)
    assert not s[45]["exceeds_k186_possible"]
    assert s[31]["sidon_rate_upper_pct"] > 16.12


@pytest.mark.parametrize(
    "name,exp_dim,exp_distinct,exp_d2",
    [
        ("K186", 5, 31, [30]),
        ("K270", 4, 15, [0, 24]),
        ("K378", 6, 63, [36]),
        ("K558", 7, 93, [12, 30, 42]),
    ],
)
def test_shifted_fold_cz_algebra(name: str, exp_dim: int, exp_distinct: int, exp_d2: list[int]):
    code = build_trinomial_4d_koszul(name)
    fcz = verify_shifted_fold_cz_algebra(code)
    assert fcz["valid_shifts"] == code["L"]
    assert fcz["distinct_logical_actions"] == exp_distinct
    assert fcz["max_pair_overlap"] == 0
    assert fcz["max_diag_S"] == 0
    assert fcz["single_ranks"] == [code["k"]]
    assert fcz["algebra_span_dim"] == exp_dim
    assert fcz["depth2_pair_ranks"] == exp_d2


def test_k186_30_logical_escape_determinism():
    k186 = build_trinomial_4d_koszul("K186")
    root = build_k186_root_code_31_5()
    assert root["k"] == 5
    for b in ("Z", "X"):
        ce, _ = build_k186_escape30_circuit(k186, root, b, rounds=1, p=0.0)
        de, oe = ce.compile_detector_sampler().sample(8, separate_observables=True)
        assert not np.any(de) and not np.any(oe)


def test_serialized_witnesses_v02():
    audit = json.loads((ROOT / "data" / "referee_audit_results.json").read_text())
    k186 = build_trinomial_4d_koszul("K186")
    ent = audit["audit1_bounds"]["K186"]
    okX, wX = verify_witness(k186["H_Z"], k186["L_Z"], ent["witX"])
    okZ, wZ = verify_witness(k186["H_X"], k186["L_X"], ent["witZ"])
    assert okX and okZ and wX == 9 and wZ == 9

    v02 = json.loads((ROOT / "data" / "v02_certificates.json").read_text())
    for cname, exp_w in [("K270", 12), ("K378", 12), ("K558", 13)]:
        code = build_trinomial_4d_koszul(cname)
        e2 = v02["witnesses_and_r2_mitm"]["witnesses"][cname]
        okX, wX = verify_witness(code["H_Z"], code["L_Z"], e2["witX"])
        okZ, wZ = verify_witness(code["H_X"], code["L_X"], e2["witZ"])
        assert okX and okZ and wX == exp_w and wZ == exp_w
