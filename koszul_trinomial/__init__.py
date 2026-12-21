"""High-rate 4D trinomial Koszul single-shot qLDPC code family."""
from .codes import (
    SECTORS_4D,
    SEC_IDX_4D,
    TRINOMIAL_FAMILY,
    build_trinomial_4d_koszul,
    build_hodge_involution_J,
    verify_shifted_fold_cz_algebra,
    verify_sidon_rate_bound,
    build_k186_root_code_31_5,
)
from .circuits import (
    DEPTH13_UNIVERSAL_SCHEDULE,
    build_trinomial_depth13_circuit,
    build_k186_escape30_circuit,
)
