"""Pytest suite for koszul4d-trinomial v0.1.0."""
from __future__ import annotations

import json
import pathlib
import numpy as np
import pytest

from koszul_trinomial.codes import (
    TRINOMIAL_FAMILY,
    build_trinomial_4d_koszul,
    verify_shifted_fold_cz_algebra,
    verify_sidon_rate_bound,
    build_k186_root_code_31_5,
)
from koszul_trinomial.circuits import (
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
    for b in ("Z", "X"):
        c0, _ = build_trinomial_depth13_circuit(code, b, rounds=2, p=0.0, noise_model="SD6")
        d0, o0 = c0.compile_detector_sampler().sample(8, separate_observables=True)
        assert not np.any(d0) and not np.any(o0)


def test_sidon_bound():
    s = verify_sidon_rate_bound(45)
    assert not s[45]["exceeds_k186_possible"]
    assert s[31]["sidon_rate_upper_pct"] > 16.12


@pytest.mark.parametrize("name,exp_dim", [("K186", 5), ("K270", 4), ("K378", 6)])
def test_shifted_fold_cz_algebra(name: str, exp_dim: int):
    code = build_trinomial_4d_koszul(name)
    fcz = verify_shifted_fold_cz_algebra(code)
    assert fcz["valid_shifts"] == code["L"]
    assert fcz["max_pair_overlap"] == 0
    assert fcz["max_diag_S"] == 0
    assert fcz["single_ranks"] == [code["k"]]
    assert fcz["algebra_span_dim"] == exp_dim


def test_k186_30_logical_escape_determinism():
    k186 = build_trinomial_4d_koszul("K186")
    root = build_k186_root_code_31_5()
    assert root["k"] == 5
    for b in ("Z", "X"):
        ce, _ = build_k186_escape30_circuit(k186, root, b, rounds=1, p=0.0)
        de, oe = ce.compile_detector_sampler().sample(8, separate_observables=True)
        assert not np.any(de) and not np.any(oe)


def test_serialized_witnesses():
    audit = json.loads((ROOT / "data" / "referee_audit_results.json").read_text())
    for cname in ("K186", "K270", "K378"):
        code = build_trinomial_4d_koszul(cname)
        entry = audit["audit1_bounds"][cname]
        okX, wX = verify_witness(code["H_Z"], code["L_Z"], entry["witX"])
        okZ, wZ = verify_witness(code["H_X"], code["L_X"], entry["witZ"])
        assert okX and wX == entry["dX_ub"]
        assert okZ and wZ == entry["dZ_ub"]
