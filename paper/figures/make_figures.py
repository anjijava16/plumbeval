"""Draw the result figures from ../experiments/results.json."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
R = json.loads((HERE.parent / "experiments" / "results.json").read_text())
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlelocation": "left", "legend.frameon": False, "pdf.fonttype": 42, "lines.linewidth": 1.3, "lines.markersize": 4,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#e4e4e4", "grid.linewidth": 0.5, "axes.axisbelow": True})
STYLE = {
    "zero": ("Failure scored 0", "#D55E00", "o", "-"),
    "drop": ("Failure left out", "#B8860B", "s", "--"),
    "counted": ("Left out, at most 2% allowed", "#0072B2", "^", "-"),
    "worst": ("Failure counted against system", "#444444", "D", ":"),
}


def gates():
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.35), sharey=True, layout="constrained")
    rates = [0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3]
    panels = [("(a) Bad system released, random failures", "gates", "random"),
              ("(b) Bad system released, selective failures", "gates", "selective"),
              ("(c) Good system held back, random failures", "blocked_good", "random")]
    for ax, (title, table, kind) in zip(axes, panels):
        for key, (label, colour, marker, dash) in STYLE.items():
            cell = [R[table][f"{kind}/{r}"] for r in rates]
            ys = [(c["false_pass"] if table == "gates" else c)[key] * 100 for c in cell]
            ax.plot([r * 100 for r in rates], ys, dash, marker=marker, color=colour, label=label, clip_on=False, zorder=3)
        ax.set_title(title)
        ax.set_xlabel("Judge failure rate" + (" on correct answers" if kind == "selective" else "") + " (%)")
        ax.set_xlim(-0.8, 31); ax.set_ylim(-2, 102); ax.set_yticks(range(0, 101, 20))
    axes[0].set_ylabel("Share of gate decisions (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=4, handlelength=2.6)
    fig.savefig(HERE / "gates.pdf"); fig.savefig("/tmp/gates.png", dpi=200)


def comparison():
    fig, axes = plt.subplots(1, 2, figsize=(3.45, 2.3), sharey=True, layout="constrained")
    sizes = [20, 50, 100, 200, 500, 1000]
    rules = {"drop": ("Any drop", "#D55E00", "o", "-"), "drop2": ("Drop of 2 points", "#B8860B", "s", "--"),
             "paired": ("Paired interval", "#0072B2", "^", "-")}
    for ax, title, get in ((axes[0], "(a) No real change", lambda n: R["compare"][str(n)]["false_alarm"]),
                           (axes[1], "(b) Real 3 to 8 point drop", lambda n: R["compare"][str(n)]["detected"]["medium"])):
        for key, (label, colour, marker, dash) in rules.items():
            ax.plot(sizes, [get(n)[key] * 100 for n in sizes], dash, marker=marker, color=colour, label=label, clip_on=False, zorder=3)
        ax.set_xscale("log"); ax.set_xticks([20, 100, 500], ["20", "100", "500"]); ax.minorticks_off()
        ax.set_xlim(17, 1200); ax.set_ylim(-2, 102); ax.set_title(title); ax.set_xlabel("Cases in the test set")
    axes[0].set_ylabel("Reported as regression (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3, handlelength=2, columnspacing=1, handletextpad=0.4)
    fig.savefig(HERE / "compare.pdf"); fig.savefig("/tmp/compare.png", dpi=250)


gates(); comparison()
