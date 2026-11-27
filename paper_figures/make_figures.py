"""Build the paper's figures (vector PDF) and tables (LaTeX) from the result CSVs.

    python paper_figures/make_figures.py

Every number in the tables is read from results/, so the paper cannot drift from the
experiments. Outputs go to paper_figures/figures/ and paper_figures/tables/.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RES = ROOT / "results"
FIG = ROOT / "paper_figures" / "figures"
TAB = ROOT / "paper_figures" / "tables"

from sds import Scenario, make_policy  # noqa: E402
from sds.config import with_package  # noqa: E402
from sds.simulation import Simulation  # noqa: E402

COL1, COL2 = 3.5, 7.16   # IEEE single- and double-column widths, inches
# Okabe-Ito colour-blind-safe palette.
C = {"cost_aware": "#009E73", "wta_greedy": "#8C6D31", "wta_sap3": "#CC79A7", "sap3": "#56B4E9",
     "sapk": "#D55E00", "sapk_nocheck": "#999999", "sap": "#E69F00", "sap2": "#0072B2",
     "sap_no_probe": "#000000"}
NAMES = {"cost_aware": "Cost-aware", "wta_greedy": "Greedy WTA", "wta_sap3": "WTA + SAP-3 probing",
         "sap3": "SAP-3", "sapk": "SAP-K (proposed)", "sapk_nocheck": "SAP-K without self-check",
         "sap": "Basic probing (SAP)", "sap2": "Time-locked (SAP-2)", "sap_no_probe": "No probing"}
CASES = ["C-100-passive", "C-140-passive", "C-140-scripted", "A-160-passive", "A-160-scripted",
         "A-160-reactive", "A-220-reactive", "H-300-scripted"]
CASE_LABEL = {c: c.replace("-passive", " P").replace("-scripted", " S").replace("-reactive", " R")
              for c in CASES}

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.6,
    "lines.linewidth": 1.1, "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


PREVIEW = None   # set to a folder to also write PNG previews


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf")
    if PREVIEW:
        fig.savefig(Path(PREVIEW) / f"{name}.png", dpi=220)
    plt.close(fig)


def fmt_p(p: float) -> str:
    if p < 1e-4:
        return r"$<10^{-4}$"
    if p >= 1e-3:
        return f"{p:.3f}"
    return "$" + f"{p:.1e}".replace("e-0", r"\times10^{-") + "}$"


# ------------------------------------------------------------------ figures
def fig_timeline():
    """One raid under SAP-K: SI, mode, probes and leaks over time."""
    sc = with_package(Scenario(), "akash_l70_d4").with_(swarm_size=220, decoy_behaviour="reactive")
    sim = Simulation(sc, make_policy("sapk"), seed=3)
    rec, assign = [], sim.policy.assign

    def logged(s, t):
        rec.append((t, s.si, s.probes, sum(d.state == "leaked" and not d.is_decoy for d in s.drones)))
        return assign(s, t)

    sim.policy.assign = logged
    sim.run()
    t, si, probes, leaks = map(np.array, zip(*rec))
    fig, ax = plt.subplots(figsize=(COL1, 2.4))
    ax.fill_between(t, 0, 1, where=si < 1, color="#56B4E9", alpha=0.15, lw=0,
                    transform=ax.get_xaxis_transform(), label="SI < 1: probe, save money")
    ax.fill_between(t, 0, 1, where=si >= 1, color="#D55E00", alpha=0.12, lw=0,
                    transform=ax.get_xaxis_transform(), label="SI ≥ 1: no probes, greedy WTA")
    ax.plot(t, si, color="black", lw=0.9, label="Saturation index")
    ax.axhline(1, color="grey", ls=":", lw=0.8)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Saturation index")
    ax.set_ylim(0, max(4, si.max() * 1.05))
    ax2 = ax.twinx()
    ax2.plot(t, probes, color="#0072B2", lw=1.0, ls="--", label="Cumulative probes")
    ax2.plot(t, leaks * 10, color="#D55E00", lw=1.0, ls="-.", label="Real leaks × 10")
    ax2.set_ylabel("Count")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False,
              fontsize=6, handlelength=1.8, columnspacing=1.0)
    ax.set_xlim(t.min(), t.max())
    save(fig, "fig_timeline")


def fig_main():
    s = pd.read_csv(RES / "sapk_main.csv")
    show = ["cost_aware", "wta_greedy", "wta_sap3", "sap3", "sapk"]
    x = np.arange(len(CASES))
    w = 0.8 / len(show)
    fig, ax = plt.subplots(figsize=(COL2, 2.3))
    for i, p in enumerate(show):
        sub = s[s.variant == p].set_index("param").loc[CASES]
        ax.bar(x + (i - len(show) / 2 + 0.5) * w, sub.leaked_real, w, yerr=sub.leaked_real_ci,
               color=C[p], label=NAMES[p], error_kw={"elinewidth": 0.6, "capsize": 1.2})
    ax.set_xticks(x, [CASE_LABEL[c] for c in CASES])
    ax.set_ylabel("Real drones leaked per raid")
    ax.legend(ncol=5, frameon=False, loc="upper left", bbox_to_anchor=(0, 1.15))
    ax.grid(axis="y", alpha=0.3, lw=0.5)
    ax.set_axisbelow(True)
    save(fig, "fig_main")


def fig_ablation():
    c = pd.read_csv(RES / "sapk_contrasts.csv")
    rows = [("sapk vs sapk_nokey", "Keyed challenge"), ("sapk vs sapk_nobase", "Behavioural baseline"),
            ("sapk vs sapk_nocheck", "Self-check"), ("sapk vs sapk_nogate", "Probe gating"),
            ("sapk vs sapk_cal", "SI-adaptive engagement"), ("sapk vs sapk_nolearn", "Learned kill probabilities")]
    m = np.array([[c[(c.contrast == k) & (c.param == case)].mean_diff.iloc[0] for case in CASES]
                  for k, _ in rows])
    p = np.array([[c[(c.contrast == k) & (c.param == case)].p_value.fillna(1).iloc[0] for case in CASES]
                  for k, _ in rows])
    fig, ax = plt.subplots(figsize=(COL1, 2.0))
    lim = 7.5
    im = ax.imshow(np.clip(m, -lim, lim), cmap="RdBu", vmin=-lim, vmax=lim, aspect="auto")
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            star = "*" if p[i, j] < 0.01 else ""
            ax.text(j, i, f"{m[i, j]:+.1f}{star}", ha="center", va="center", fontsize=5.5,
                    color="white" if abs(m[i, j]) > 4 else "black")
    ax.set_xticks(range(len(CASES)), [CASE_LABEL[k] for k in CASES], rotation=45, ha="right")
    ax.set_yticks(range(len(rows)), [r[1] for r in rows])
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("Drones saved by the part", fontsize=6)
    cb.ax.tick_params(labelsize=6)
    save(fig, "fig_ablation")


def fig_keymatch():
    k = pd.read_csv(RES / "sapk_keymatch.csv")
    fig, ax = plt.subplots(figsize=(COL1, 2.0))
    for p in ["wta_greedy", "sapk_nocheck", "sapk"]:
        sub = k[k.variant == p].sort_values("param")
        ax.errorbar(sub.param, sub.leaked_real, yerr=sub.leaked_real_ci, marker="o", ms=3,
                    capsize=2, color=C[p], label=NAMES[p], elinewidth=0.6)
    ax.axvline(0.25, ls=":", color="grey", lw=0.8)
    ax.text(0.26, ax.get_ylim()[1] * 0.98, "guessing", fontsize=6, va="top", color="grey")
    ax.set_xlabel("Probability that a decoy matches the key")
    ax.set_ylabel("Real drones leaked per raid")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(alpha=0.3, lw=0.5)
    save(fig, "fig_keymatch")


def fig_worlds():
    w = pd.read_csv(RES / "sapk_worlds.csv")
    saved = w.wta_greedy - w.sapk
    fig, axes = plt.subplots(1, 2, figsize=(COL2, 2.0), gridspec_kw={"width_ratios": [1, 1.3]})
    axes[0].hist(saved, bins=35, color=C["sapk"], alpha=0.85)
    axes[0].axvline(0, color="black", lw=0.8)
    axes[0].axvline(saved.mean(), color="black", ls="--", lw=0.8)
    axes[0].set_xlabel("Real drones saved per raid vs greedy WTA")
    axes[0].set_ylabel("Random worlds")
    marker = {"passive": "o", "scripted": "s", "reactive": "^"}
    for beh, g in w.groupby("behaviour"):
        axes[1].scatter(g.decoy_fraction, g.wta_greedy - g.sapk, s=5, alpha=0.45, marker=marker[beh],
                        label=beh, lw=0)
    bins = np.linspace(0.2, 0.7, 6)
    mid = (bins[:-1] + bins[1:]) / 2
    mean = [saved[(w.decoy_fraction >= a) & (w.decoy_fraction < b)].mean() for a, b in zip(bins[:-1], bins[1:])]
    axes[1].plot(mid, mean, color="black", marker="D", ms=3, label="bin mean")
    axes[1].axhline(0, color="grey", lw=0.8)
    axes[1].set_xlabel("True decoy share of the raid")
    axes[1].set_ylabel("Drones saved")
    axes[1].legend(frameon=False, ncol=4, loc="upper left", fontsize=6)
    axes[1].set_ylim(-12, 25)
    for a in axes:
        a.grid(alpha=0.3, lw=0.5)
    save(fig, "fig_worlds")


def fig_dilemma():
    d = pd.read_csv(RES / "final_dilemma.csv")
    fig, ax = plt.subplots(figsize=(COL1, 2.0))
    for p in ["sap_no_probe", "sap", "sap2", "sap3"]:
        sub = d[d.policy == p].sort_values("param")
        ax.errorbar(sub.param, sub.leaked_real, yerr=sub.leaked_real_ci, marker="o", ms=3, capsize=2,
                    color=C[p], label=NAMES[p] if p != "sap3" else "Time-locked + baseline (SAP-3)",
                    elinewidth=0.6)
    ax.set_xlabel("Decoy jink rate (per second)")
    ax.set_ylabel("Real drones leaked per raid")
    ax.legend(frameon=False, fontsize=6)
    ax.grid(alpha=0.3, lw=0.5)
    save(fig, "fig_dilemma")


def fig_si_validation():
    path = RES / "journal_si_validation.csv"
    if not path.exists():
        print("  skip fig_si_validation (run run_journal_checks.py)")
        return
    dv = pd.read_csv(path)
    fig, ax = plt.subplots(figsize=(COL1, 2.0))
    edges = np.array([0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 5.0, 10.0])
    for p in ["wta_greedy", "sapk"]:
        g = dv[dv.variant == p]
        idx = np.digitize(g.peak_si, edges)
        xs, ys, es = [], [], []
        for b in range(1, len(edges)):
            v = g.leak_rate_real[idx == b]
            if len(v) >= 5:
                xs.append(np.sqrt(edges[b - 1] * edges[b]))
                ys.append(v.mean())
                es.append(1.96 * v.std() / np.sqrt(len(v)))
        ax.errorbar(xs, ys, yerr=es, marker="o", ms=3, capsize=2, color=C[p], label=NAMES[p],
                    elinewidth=0.6)
    ax.axvline(1, color="grey", ls=":", lw=0.8)
    ax.set_xscale("log")
    ticks = [0.3, 0.5, 1, 2, 3, 5]
    ax.set_xticks(ticks, [f"{v:g}" for v in ticks])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlabel("Peak saturation index of the raid")
    ax.set_ylabel("Share of real drones leaked")
    ax.legend(frameon=False)
    ax.grid(alpha=0.3, lw=0.5)
    save(fig, "fig_si_validation")


def fig_sobol():
    path = RES / "sobol_indices.csv"
    if not path.exists():
        print("  skip fig_sobol (run run_sobol.py)")
        return
    t = pd.read_csv(path)
    labels = {"decoy_fraction": "Decoy share", "swarm_size": "Swarm size", "jink_rate": "Decoy jink rate",
              "react_real": "Real response rate", "react_decoy": "Decoy response rate",
              "weather": "Visibility", "classify_noise_x": "Classifier noise", "pk_x": "Kill probability",
              "magazine_x": "Magazine depth"}
    fig, ax = plt.subplots(figsize=(COL1, 2.3))
    y = np.arange(len(t))
    ax.barh(y + 0.2, t.ST, 0.38, xerr=t.ST_conf, color="#D55E00", label="Total index $S_T$",
            error_kw={"elinewidth": 0.5, "capsize": 1.2})
    ax.barh(y - 0.2, t.S1, 0.38, xerr=t.S1_conf, color="#0072B2", label="First-order index $S_1$",
            error_kw={"elinewidth": 0.5, "capsize": 1.2})
    ax.set_yticks(y, [labels[n] for n in t.parameter])
    ax.invert_yaxis()
    ax.axvline(0, color="black", lw=0.6)
    ax.set_xlabel("Sobol index of SAP-K's advantage over greedy WTA")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(axis="x", alpha=0.3, lw=0.5)
    save(fig, "fig_sobol")


# ------------------------------------------------------------------- tables
def tab_main():
    s = pd.read_csv(RES / "sapk_main.csv")
    holm_path = RES / "journal_contrasts_holm.csv"
    c = pd.read_csv(holm_path) if holm_path.exists() else pd.read_csv(RES / "sapk_contrasts.csv")
    pcol = "p_holm" if "p_holm" in c else "p_value"
    show = ["cost_aware", "wta_greedy", "wta_sap3", "sap3", "sapk"]
    lines = [r"\begin{tabular}{l rrrrr r r}", r"\toprule",
             r"Case & Cost-aware & Greedy WTA & WTA+SAP-3 & SAP-3 & \textbf{SAP-K} & Saved & $p_{\mathrm{Holm}}$ \\",
             r"\midrule"]
    for case in CASES:
        vals = s[s.param == case].set_index("variant")
        cells = []
        best = min(vals.loc[p, "leaked_real"] for p in show)
        for p in show:
            v = vals.loc[p, "leaked_real"]
            txt = f"{v:.2f}"
            cells.append(rf"\textbf{{{txt}}}" if np.isclose(v, best) else txt)
        r = c[(c.contrast == "sapk vs wta_greedy") & (c.param == case)].iloc[0]
        lines.append(rf"{CASE_LABEL[case]} & " + " & ".join(cells)
                     + rf" & {r.mean_diff:+.2f}$\pm${r.ci95:.2f} & {fmt_p(r[pcol])} \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "tab_main.tex").write_text("\n".join(lines) + "\n")


def tab_baselines():
    s = pd.read_csv(RES / "baseline_study.csv")
    cases = ["C-100-passive", "C-120-passive", "C-140-passive", "C-140-scripted", "A-160-passive",
             "A-160-scripted", "A-220-scripted"]
    rows = [("wta_greedy", "Greedy WTA, no probing"), ("voi", "Myopic VoI probing"),
            ("sap_price", "Shadow-priced VoI"), ("wta_price", "WTA + shadow-priced VoI"),
            ("wta_always", "WTA + probing always on"), ("wta_sap2", "WTA + SAP-2 probing"),
            ("wta_sap3", "WTA + SAP-3 probing")]
    lab = {c: CASE_LABEL.get(c, c.replace("-passive", " P").replace("-scripted", " S")) for c in cases}
    lines = [r"\begin{tabular}{l " + "r" * len(cases) + "}", r"\toprule",
             "Policy & " + " & ".join(lab[c] for c in cases) + r" \\", r"\midrule"]
    for p, name in rows:
        vals = s[s.variant == p].set_index("param").loc[cases]
        lines.append(name + " & " + " & ".join(f"{v:.2f}" for v in vals.leaked_real) + r" \\")
    p = s[s.variant == "voi"].probes.mean()
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "tab_baselines.tex").write_text("\n".join(lines) + "\n")
    return p


def tab_sensitivity():
    path = RES / "journal_sensitivity.csv"
    if not path.exists():
        print("  skip tab_sensitivity (run run_journal_checks.py)")
        return
    d = pd.read_csv(path)
    cases = ["C-140-scripted", "A-160-reactive", "A-220-reactive"]
    names = {"key_directions": r"Key directions $m$", "key_match_real": r"Real match prob.\ $q$",
             "model_key_decoy": r"Model decoy rate $\hat r_d$", "probe_misfit_max": r"Misfit tolerance $\epsilon$",
             "calib_min_probes": r"Self-check warm-up $n_0$", "pk_prior_n": r"$P_k$ prior strength $\kappa$",
             "leak_cost": r"Leak cost $L$", "tl_window": r"Latency window $\tau_w$ (s)"}
    lines = [r"\begin{tabular}{l l rrr}", r"\toprule",
             r"Setting & Value & " + " & ".join(CASE_LABEL[c] for c in cases) + r" \\", r"\midrule"]
    for setting in d.setting.unique():
        name, value = setting.split("=")
        row = d[d.setting == setting].set_index("param")
        cells = []
        for c in cases:
            r = row.loc[c]
            txt = f"{r.mean_diff:+.2f}"
            cells.append(txt + ("$^*$" if r.p_value < 0.01 else ""))
        lines.append(f"{names[name]} & {float(value):g} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "tab_sensitivity.tex").write_text("\n".join(lines) + "\n")


NON_PROBING = ("wta_greedy", "wta_opt", "cridaa", "bbo", "drl")


def load_baselines():
    """Modern-baseline results, with the deep-RL agent added when run_drl.py has been run."""
    s = pd.read_csv(RES / "access_main.csv")
    c = pd.read_csv(RES / "access_contrasts.csv")
    if (RES / "drl_main.csv").exists():
        d = pd.read_csv(RES / "drl_main.csv")
        s = pd.concat([s, d[d.variant == "drl"]], ignore_index=True)
        dc = pd.read_csv(RES / "drl_contrasts.csv")
        c = pd.concat([c, dc[dc.contrast == "sapk vs drl"]], ignore_index=True)
    return s, c


def tab_access():
    """SAP-K against the modern baselines (run_access_study.py)."""
    path = RES / "access_main.csv"
    if not path.exists():
        print("  skip tab_access (run run_access_study.py)")
        return
    s, c = load_baselines()
    show = [("wta_greedy", "Greedy WTA"), ("wta_opt", "Exact WTA"), ("cridaa", "CRIDAA$^\\dagger$"),
            ("bbo", "Learned"), ("drl", "Deep RL"), ("sap3", "SAP-3"), ("sapk", "\\textbf{SAP-K}")]
    show = [x for x in show if x[0] in set(s.variant)]
    lines = [r"\begin{tabular}{l " + "r" * len(show) + " rr}", r"\toprule",
             "Case & " + " & ".join(n for _, n in show) + r" & Saved$^\ddagger$ & $p_{\mathrm{Holm}}$ \\",
             r"\midrule"]
    for case in CASES:
        vals = s[s.param == case].set_index("variant")
        best = min(vals.loc[p, "leaked_real"] for p, _ in show)
        cells = []
        for p, _ in show:
            v = vals.loc[p, "leaked_real"]
            cells.append(rf"\textbf{{{v:.2f}}}" if np.isclose(v, best) else f"{v:.2f}")
        others = [b for b in NON_PROBING if b in vals.index]
        best_base = min(others, key=lambda b: vals.loc[b, "leaked_real"])
        r = c[(c.contrast == f"sapk vs {best_base}") & (c.param == case)].iloc[0]
        lines.append(rf"{CASE_LABEL[case]} & " + " & ".join(cells)
                     + rf" & {r.mean_diff:+.2f}$\pm${r.ci95:.2f} & {fmt_p(r.p_holm)} \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "tab_access.tex").write_text("\n".join(lines) + "\n")


def numbers():
    """Key numbers quoted in the text, written as LaTeX macros."""
    w = pd.read_csv(RES / "sapk_worlds.csv")
    saved = w.wta_greedy - w.sapk
    learn = w.sapk_nolearn - w.sapk
    c = pd.read_csv(RES / "sapk_contrasts.csv")
    main_c = c[c.contrast == "sapk vs wta_greedy"]
    macros = {
        "nWorlds": len(w),
        "worldSaved": f"{saved.mean():.2f}",
        "worldSavedCI": f"{1.96 * saved.std() / np.sqrt(len(saved)):.2f}",
        "worldShare": f"{100 * (saved >= 0).mean():.0f}",
        "learnGain": f"{learn.mean():.2f}",
        "learnGainCI": f"{1.96 * learn.std() / np.sqrt(len(learn)):.2f}",
        "mainMin": f"{main_c.mean_diff.min():.2f}",
        "mainMax": f"{main_c.mean_diff.max():.2f}",
    }
    for beh in ["passive", "scripted", "reactive"]:
        g = w[w.behaviour == beh]
        s_ = g.wta_greedy - g.sapk
        macros[f"world{beh.capitalize()}Share"] = f"{100 * (s_ >= 0).mean():.0f}"
        macros[f"world{beh.capitalize()}Saved"] = f"{s_.mean():+.2f}"
    acc = RES / "access_contrasts.csv"
    if acc.exists():
        am, a = load_baselines()
        best = []
        for case in CASES:
            v = am[am.param == case].set_index("variant").leaked_real
            b = min((k for k in NON_PROBING if k in v.index), key=lambda k: v[k])
            best.append(a[(a.contrast == f"sapk vs {b}") & (a.param == case)].iloc[0])
        best = pd.DataFrame(best)
        macros["accMin"] = f"{best.mean_diff.min():.2f}"
        macros["accMax"] = f"{best.mean_diff.max():.2f}"
        macros["accWins"] = int((best.p_holm < 0.05).sum())
        macros["accHolmMax"] = f"{best.p_holm.max():.1e}".replace("e-0", r"\times10^{-").replace("e-", r"\times10^{-") + "}"
        macros["accWinsSig"] = int((best.p_holm < 0.05).sum())
        for b in ("wta_opt", "cridaa", "bbo", "drl"):
            g = a[a.contrast == f"sapk vs {b}"]
            if g.empty:
                continue
            macros[f"acc{b.replace('_', '').capitalize()}Min"] = f"{g.mean_diff.min():.2f}"
            macros[f"acc{b.replace('_', '').capitalize()}Max"] = f"{g.mean_diff.max():.2f}"
        sob = RES / "sobol_indices.csv"
    if sob.exists():
        so = pd.read_csv(sob).set_index("parameter")
        samples = pd.read_csv(RES / "sobol_samples.csv")
        macros["sobolPoints"] = len(samples)
        macros["sobolGain"] = f"{samples.gain.mean():.2f}"
        macros["sobolShare"] = f"{100 * (samples.gain >= 0).mean():.0f}"
        macros["sobolSOneSum"] = f"{so.S1.clip(lower=0).sum():.2f}"
        for name, key in [("swarm_size", "Swarm"), ("decoy_fraction", "Decoy"), ("magazine_x", "Mag"),
                          ("classify_noise_x", "Noise"), ("pk_x", "Pk"), ("react_real", "ReactReal"),
                          ("react_decoy", "ReactDecoy")]:
            macros[f"st{key}"] = f"{so.loc[name, 'ST']:.2f}"
    wil = RES / "wilcoxon_checks.csv"
    if wil.exists():
        w = pd.read_csv(wil)
        nl = w[w.contrast != "sapk vs drl"]
        macros["wilcoxonMax"] = f"{nl.p_wilcoxon.max():.1e}".replace("e-0", r"\times10^{-") + "}"
        si = RES / "journal_si_validation.csv"
    if si.exists():
        dv = pd.read_csv(si)
        for pol, key in [("wta_greedy", "Wta"), ("sapk", "Sapk")]:
            g = dv[dv.variant == pol]
            macros[f"siBelow{key}"] = f"{100 * g[g.peak_si < 1].leak_rate_real.mean():.1f}"
            macros[f"siAbove{key}"] = f"{100 * g[g.peak_si >= 1].leak_rate_real.mean():.1f}"
            macros[f"siRho{key}"] = f"{g[['peak_si', 'leak_rate_real']].corr(method='spearman').iloc[0, 1]:.2f}"
        macros["siRuns"] = len(dv)
    sens = RES / "journal_sensitivity.csv"
    if sens.exists():
        d = pd.read_csv(sens)
        macros["sensMax"] = f"{d.mean_diff.abs().max():.2f}"
        macros["sensSig"] = int((d.p_value < 0.01).sum())
        macros["sensN"] = len(d)
    holm = RES / "journal_contrasts_holm.csv"
    if holm.exists():
        h = pd.read_csv(holm)
        m = h[h.contrast == "sapk vs wta_greedy"]
        macros["holmMainMax"] = f"{m.p_holm.max():.1e}".replace("e-0", r"\times10^{-") + "}"
        timing = RES / "journal_timing.csv"
    if timing.exists():
        t = pd.read_csv(timing)
        if "max_ms" in t:
            macros["sapkMaxMs"] = f"{t[t.policy == 'sapk'].max_ms.max():.1f}"
        macros["sapkMeanMs"] = f"{t[t.policy == 'sapk'].mean_ms.max():.2f}"
    text = "\n".join(rf"\newcommand{{\{k}}}{{{v}}}" for k, v in macros.items())
    (TAB / "numbers.tex").write_text(text + "\n")


def main():
    global PREVIEW
    if len(sys.argv) > 2 and sys.argv[1] == "--preview":
        PREVIEW = sys.argv[2]
        Path(PREVIEW).mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    for f in (fig_timeline, fig_main, fig_ablation, fig_keymatch, fig_worlds, fig_dilemma,
              fig_si_validation, fig_sobol):
        print("  ", f.__name__)
        f()
    tab_main()
    tab_baselines()
    tab_sensitivity()
    tab_access()
    numbers()
    print("wrote paper_figures/figures/*.pdf and paper_figures/tables/*.tex")


if __name__ == "__main__":
    main()
