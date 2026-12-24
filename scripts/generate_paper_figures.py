"""Generates crisp 300-DPI publication figures for Paper 3 v0.2.0 directly from verified JSON datasets."""
from __future__ import annotations

import json
import pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PAPER = ROOT / "paper"
PAPER.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.labelsize": 10.5,
    "axes.titlesize": 11,
    "legend.fontsize": 8.4,
    "figure.dpi": 300,
    "axes.grid": True,
    "grid.alpha": 0.25,
})


def make_fig1_sidon_pareto():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.1))

    # Left: Sidon rate ceiling vs odd L and achieved 4D trinomial family
    Ls = np.arange(11, 97, 2)
    sidon_pct = 100.0 * np.floor((1.0 + np.sqrt(4 * Ls - 3)) / 2.0) / Ls
    ax1.plot(Ls, sidon_pct, "--", color="#555555", lw=1.6, label=r"Sidon ceiling $\lfloor(1+\sqrt{4L-3})/2\rfloor / L$")
    ax1.axhline(100 * 5 / 31, color="#D62728", ls=":", lw=1.2, alpha=0.8, label=r"$K_{186}$ optimum ($5/31 = 16.13\%$)")
    fam = [
        ("K186\n[[186,30,9*]]", 31, 100 * 30 / 186, "#D62728"),
        (r"K270" + "\n" + r"[[270,24,$\leq$12]]", 45, 100 * 24 / 270, "#1F77B4"),
        (r"K378" + "\n" + r"[[378,36,$\leq$12]]", 63, 100 * 36 / 378, "#2CA02C"),
        (r"K558" + "\n" + r"[[558,42,$\leq$13]]", 93, 100 * 42 / 558, "#9467BD"),
    ]
    for lbl, L, rate, col in fam:
        ax1.scatter([L], [rate], s=85, color=col, edgecolor="black", zorder=5)
        if L == 31:
            ax1.annotate(lbl, (L, rate), xytext=(L + 3.0, rate + 2.4), fontsize=8.2, fontweight="bold", color=col)
        elif L == 45:
            ax1.annotate(lbl, (L, rate), xytext=(L - 14.0, rate - 4.5), fontsize=8.0, fontweight="bold", color=col)
        elif L == 63:
            ax1.annotate(lbl, (L, rate), xytext=(L + 2.5, rate - 1.3), fontsize=8.0, fontweight="bold", color=col)
        else:
            ax1.annotate(lbl, (L, rate), xytext=(L - 18.0, rate - 4.5), fontsize=8.0, fontweight="bold", color=col)
    ax1.set_xlabel(r"Cyclic group order $L$ ($n = 6L$ data qubits)")
    ax1.set_ylabel("Data encoding rate $k/n$ (%)")
    ax1.set_title("(a) Sidon Ceiling & 4D Trinomial Family ($c_4=0$)")
    ax1.set_xlim(9, 106)
    ax1.set_ylim(2, 34)
    ax1.legend(loc="upper right", frameon=True)

    # Right: Total physical qubits per logical vs SI1000-1x R=32 W=2 logical error rate
    audit = json.loads((DATA / "referee_audit_results.json").read_text())["audit3_si1000_reconcile"]["SI1000-1x (Gidney/v0.2.2)"]
    pts = [
        ("MS-96 [[96,6,8*]]\n(Depth-8, $w_S=6$)", 37.333, audit["MS-96"], "#7F7F7F", "s"),
        ("K186 [[186,30,9*]]\n(Depth-13, $w_S=9$)", 14.467, audit["K186"], "#D62728", "o"),
        (r"K270 [[270,24,$\leq$12]]" + "\n(Depth-13, $w_S=9$)", 26.250, audit["K270"], "#1F77B4", "^"),
        (r"K378 [[378,36,$\leq$12]]" + "\n(Depth-13, $w_S=9$)", 24.500, audit["K378"], "#2CA02C", "D"),
    ]
    for lbl, qk, rec, col, mk in pts:
        y = rec["eps_L"]
        ylo = y - rec["ci95"][0]
        yhi = rec["ci95"][1] - y
        ax2.errorbar([qk], [y], yerr=[[ylo], [yhi]], fmt=mk, ms=8, color=col, capsize=4, lw=1.6, markeredgecolor="black", zorder=5)
        ox, oy = (1.2, 1.0)
        if "MS-96" in lbl:
            ox, oy = (-11.8, 0.70)
        elif "K186" in lbl:
            ox, oy = (1.1, 1.15)
        elif "K270" in lbl:
            ox, oy = (1.1, 1.05)
        elif "K378" in lbl:
            ox, oy = (-10.8, 0.54)
        ax2.annotate(lbl, (qk, y), xytext=(qk + ox, y * oy), fontsize=7.9, fontweight="bold", color=col)
    ax2.set_yscale("log")
    ax2.set_xlabel(r"Total physical qubits per logical $Q_{\mathrm{tot}}/k = (n + m_X + m_Z)/k$")
    ax2.set_ylabel(r"Normalized equivalent error $\epsilon_L$ (SI1000-1x, $p=2\times 10^{-3}$)")
    ax2.set_title("(b) Pareto Frontier: $R=32, W=2$ Streaming (0% OSD)")
    ax2.set_xlim(11, 41)
    ax2.set_ylim(2.4e-6, 1.2e-4)

    plt.tight_layout()
    fig.savefig(PAPER / "fig1_family_sidon_pareto.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig2_showdown_and_factorial_ablation():
    show = json.loads((DATA / "r32_showdown_results.json").read_text())
    audit = json.loads((DATA / "referee_audit_results.json").read_text())
    fac = json.loads((DATA / "factorial_ablation_v02.json").read_text())
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.1))

    # Left: Bar chart of multi-regime R=32 W=2 normalized error rate (SD6, SI1000-1x, SI1000-2x at p=2e-3)
    regimes = ["SD6\n($p=2\\times 10^{-3}$)", "SI1000-1x\n(Gidney std)", "SI1000-2x\n(Strict 2x idle)"]
    codes = ["MS-96", "K186", "K270", "K378"]
    colors = {"MS-96": "#7F7F7F", "K186": "#D62728", "K270": "#1F77B4", "K378": "#2CA02C"}
    x = np.arange(len(regimes))
    width = 0.19
    datasets = [
        show["SD6_p2e-03_R32"],
        audit["audit3_si1000_reconcile"]["SI1000-1x (Gidney/v0.2.2)"],
        show["SI1000_p2e-03_R32"],
    ]
    for ci, cname in enumerate(codes):
        vals = [ds[cname]["eps_L"] for ds in datasets]
        err_lo = [ds[cname]["eps_L"] - (ds[cname].get("eps_ci95") or ds[cname].get("ci95"))[0] for ds in datasets]
        err_hi = [(ds[cname].get("eps_ci95") or ds[cname].get("ci95"))[1] - ds[cname]["eps_L"] for ds in datasets]
        ax1.bar(
            x + (ci - 1.5) * width, vals, width=width * 0.92,
            yerr=[err_lo, err_hi], capsize=3, color=colors[cname], edgecolor="black", lw=0.7, label=cname,
        )
    ax1.set_yscale("log")
    ax1.set_xticks(x)
    ax1.set_xticklabels(regimes)
    ax1.set_ylabel(r"Normalized equivalent error $\epsilon_L$ ($R=32, W=2$)")
    ax1.set_title("(a) Apples-to-Apples $R=32$ Showdown (0% OSD)")
    ax1.set_ylim(2e-6, 1.5e-4)
    ax1.legend(ncol=2, loc="upper left", frameon=True)

    # Right: 2x2 Factorial Physical-Mechanism Ablation (A, B, C, D, E at R=16, W=2, p=2e-3)
    arm_keys = ["A_SD6", "B_Meas5p", "C_IdleP10", "D_Meas5pIdle", "E_SI1000_1x"]
    arm_labels = [
        "A: SD6\n(1p, 1p)",
        "B: Meas\n(5p, 1p)",
        "C: Idle\n(1p, p/10)",
        "D: Both\n(5p, p/10)",
        "E: SI1000\n(+2p ro)",
    ]
    x2 = np.arange(len(arm_keys))
    w2 = 0.25
    for ci, cname in enumerate(["MS-96", "K186", "K270"]):
        vals = []
        elo = []
        ehi = []
        zeros = []
        for ak in arm_keys:
            rec = fac["arms"][ak]["codes"][cname]
            y = rec["eps_L"]
            lo, hi = rec["ci95"]
            if y == 0.0:
                # Plot 95% upper bound as downward arrow marker
                vals.append(hi)
                elo.append(0.0)
                ehi.append(0.0)
                zeros.append(True)
            else:
                vals.append(y)
                elo.append(max(0.0, y - lo))
                ehi.append(max(0.0, hi - y))
                zeros.append(False)
        bars = ax2.bar(
            x2 + (ci - 1.0) * w2, vals, width=w2 * 0.90,
            yerr=[elo, ehi], capsize=2.8, color=colors[cname], edgecolor="black", lw=0.7, label=cname,
        )
        for bi, is_z in enumerate(zeros):
            if is_z:
                bars[bi].set_hatch("//")
                bars[bi].set_alpha(0.55)
                ax2.text(x2[bi] + (ci - 1.0) * w2, vals[bi] * 1.15, "0/4k\n(CI)", ha="center", fontsize=6.6, color=colors[cname], fontweight="bold")
    ax2.set_yscale("log")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(arm_labels, fontsize=8.2)
    ax2.set_ylabel(r"Normalized equivalent error $\epsilon_L$ ($R=16, W=2$)")
    ax2.set_title(r"(b) $2\times 2$ Factorial Ablation ($p_{\mathrm{meas}}, p_{\mathrm{idle}}$)")
    ax2.set_ylim(4e-7, 1.6e-4)
    ax2.legend(loc="upper left", ncol=3, frameon=True, fontsize=8.0)

    plt.tight_layout()
    fig.savefig(PAPER / "fig2_r32_showdown_ablation.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig3_capacity_equivalent():
    """Capacity-equivalent physical qubit & 32-round block-failure comparison (SI1000-1x)."""
    audit = json.loads((DATA / "referee_audit_results.json").read_text())["audit3_si1000_reconcile"]["SI1000-1x (Gidney/v0.2.2)"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.8))

    labels = ["30 Logicals\n(K186 vs 5x MS-96)", "24 Logicals\n(K270 vs 4x MS-96)", "36 Logicals\n(K378 vs 6x MS-96)"]
    q_ms = [5 * 224, 4 * 224, 6 * 224]
    q_tr = [434, 630, 882]
    x = np.arange(3)
    w = 0.34
    ax1.bar(x - w / 2, q_ms, width=w, color="#7F7F7F", edgecolor="black", label="Microsoft 4D (multi-block MS-96)")
    ax1.bar(x + w / 2, q_tr, width=w, color="#1F77B4", edgecolor="black", label="4D Trinomial Koszul (single block)")
    for i in range(3):
        sav = 100.0 * (1.0 - q_tr[i] / q_ms[i])
        ax1.text(x[i] + w / 2, q_tr[i] + 35, f"-{sav:.1f}%", ha="center", fontsize=8.5, fontweight="bold", color="#1F77B4")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Total physical qubits (data + ancillas)")
    ax1.set_title("(a) Total Hardware Footprint at Equal Logical Capacity")
    ax1.set_ylim(0, 1550)
    ax1.legend(loc="upper left", frameon=True)

    p_ms1 = audit["MS-96"]["blk_fails"] / audit["MS-96"]["N"]
    p_ms_ens = [100.0 * (1.0 - (1.0 - p_ms1) ** m) for m in (5, 4, 6)]
    p_tr_ens = [
        100.0 * audit["K186"]["blk_fails"] / audit["K186"]["N"],
        100.0 * audit["K270"]["blk_fails"] / audit["K270"]["N"],
        100.0 * audit["K378"]["blk_fails"] / audit["K378"]["N"],
    ]
    ax2.bar(x - w / 2, p_ms_ens, width=w, color="#7F7F7F", edgecolor="black", label="Multi-block MS-96 ensemble")
    ax2.bar(x + w / 2, p_tr_ens, width=w, color="#D62728", edgecolor="black", label="Single-block 4D Trinomial")
    for i in range(3):
        ax2.text(x[i] - w / 2, p_ms_ens[i] + 0.2, f"{p_ms_ens[i] + 1e-9:.2f}%", ha="center", fontsize=8.2, color="#444444")
        ax2.text(x[i] + w / 2, p_tr_ens[i] + 0.2, f"{p_tr_ens[i] + 1e-9:.2f}%", ha="center", fontsize=8.2, fontweight="bold", color="#D62728")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("32-round failure risk (%)")
    ax2.set_title("(b) Equal-Capacity 32-Round Risk (SI1000-1x, $p=2\\times 10^{-3}$)")
    ax2.set_ylim(0, max(p_ms_ens) * 1.28)
    ax2.legend(loc="upper left", frameon=True)

    plt.tight_layout(w_pad=2.2)
    fig.savefig(PAPER / "fig3_capacity_equivalent.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_fig1_sidon_pareto()
    make_fig2_showdown_and_factorial_ablation()
    make_fig3_capacity_equivalent()
    print("[FIGURES GENERATED v0.2.0] fig1, fig2, fig3 saved at 300 DPI in paper/", flush=True)
