import ast
import math
import os
import shutil
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch

FIG = "figures"
NAVY = "#1F4E78"
ORANGE = "#E67E22"
SETTING_ORDER = ["plain", "antithetic", "crn", "crn+antithetic"]
SETTING_COLOR = {"plain": "#9AA5B1", "antithetic": "#7FB3D5", "crn": NAVY, "crn+antithetic": "#17A589"}
SETTING_LABEL = {"plain": "Plain", "antithetic": "Antithetic", "crn": "CRN", "crn+antithetic": "CRN + antithetic"}
SETTING_KEY = {(0, 0): "plain", (0, 1): "antithetic", (1, 0): "crn", (1, 1): "crn+antithetic"}
PROBLEM = {"mm1": "M/M/1 queue", "inventory_sS": "(s,S) inventory"}
ALGORITHM = {"random_search": "Random Search", "simulated_annealing": "Simulated Annealing"}
ALGORITHM_COLOR = {"random_search": NAVY, "simulated_annealing": ORANGE}


def out(name):
    os.makedirs(FIG, exist_ok=True)
    return os.path.join(FIG, name)


def table_png(name, header, rows, widths, fontsize=12, row_h=0.55, fig_w=11.0, good_col=None):
    n = len(rows) + 1
    fig, ax = plt.subplots(figsize=(fig_w, row_h * n + 0.1))
    ax.axis("off")
    tbl = ax.table(cellText=rows, colLabels=header, colWidths=widths,
                   cellLoc="left", bbox=[0, 0, 1, 1])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(fontsize)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#C8D1DB")
        cell.PAD = 0.04
        if r == 0:
            cell.set_facecolor(NAVY)
            cell.set_text_props(color="white", fontweight="bold")
        else:
            cell.set_facecolor("#EAF1F8" if r % 2 == 0 else "white")
            if good_col is not None and c == good_col:
                cell.set_text_props(fontweight="bold", color="#1E8449" if "Pass" in rows[r - 1][c] or "better" in rows[r - 1][c] or "Yes" in rows[r - 1][c] else "#7F8C8D")
    fig.savefig(out(name), dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_flow(name):
    fig, ax = plt.subplots(figsize=(12, 3.8))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 3.8)
    ax.axis("off")
    steps = [
        ("experiments.py", "Loops over runs\nand settings", "#D5D8DC"),
        ("algorithms.py", "Picks a candidate\n(random or annealing)", "#D2B4DE"),
        ("benchmarks.py", "Event-driven simulation,\nreturns a noisy cost", "#A3E4D7"),
        ("algorithms.py", "Keeps the best\nestimated cost", "#D2B4DE"),
        ("experiments.py", "Scores the true cost\nand the gap", "#D5D8DC"),
        ("results.csv", "One row per\ncheckpoint", "#D5D8DC"),
    ]
    w, gap, x0, y, h = 1.65, 0.35, 0.15, 0.8, 1.5
    centers = []
    for i, (title, sub, color) in enumerate(steps):
        x = x0 + i * (w + gap)
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.1",
                                    facecolor=color, edgecolor="#566573", linewidth=1))
        ax.text(x + w / 2, y + h * 0.7, title, ha="center", va="center", fontsize=11, fontweight="bold")
        ax.text(x + w / 2, y + h * 0.33, sub, ha="center", va="center", fontsize=9.5)
        centers.append(x + w / 2)
        if i < len(steps) - 1:
            ax.annotate("", xy=(x + w + gap - 0.02, y + h / 2), xytext=(x + w + 0.02, y + h / 2),
                        arrowprops=dict(arrowstyle="->", color="#566573", lw=1.5))
    top = y + h + 0.75
    ax.plot([centers[3], centers[3], centers[1]], [y + h, top, top], color="#566573", lw=1.5)
    ax.annotate("", xy=(centers[1], y + h + 0.03), xytext=(centers[1], top),
                arrowprops=dict(arrowstyle="->", color="#566573", lw=1.5))
    ax.text((centers[1] + centers[3]) / 2, top + 0.2, "repeat until the simulation budget is used",
            ha="center", fontsize=10.5, style="italic")
    fig.savefig(out(name), dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_final_gap(res, name):
    fin = res[res.budget_used == res.budget_used.max()]
    g = fin.groupby(["problem", "algorithm", "crn", "antithetic"])["gap"].agg(["mean", "std", "count"]).reset_index()
    g["se"] = g["std"] / np.sqrt(g["count"])
    g["setting"] = [SETTING_KEY[(c, a)] for c, a in zip(g.crn, g.antithetic)]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.4), sharey=True)
    for ax, prob in zip(axes, PROBLEM):
        for ai, alg in enumerate(ALGORITHM):
            for k, setting in enumerate(SETTING_ORDER):
                r = g[(g.problem == prob) & (g.algorithm == alg) & (g.setting == setting)].iloc[0]
                x = ai + (k - 1.5) * 0.2
                lower = min(r.se, 0.8 * r["mean"])
                ax.bar(x, r["mean"], width=0.18, color=SETTING_COLOR[setting],
                       label=SETTING_LABEL[setting] if (prob == "mm1" and ai == 0) else None)
                ax.errorbar(x, r["mean"], yerr=[[lower], [r.se]], color="black", capsize=3, lw=1)
                ax.text(x, (r["mean"] + r.se) * 1.12, f"{r['mean']:.3f}", ha="center", va="bottom", fontsize=8.5, rotation=90)
        ax.set_yscale("log")
        ax.set_ylim(1e-3, 3)
        ax.set_xticks(range(len(ALGORITHM)))
        ax.set_xticklabels(ALGORITHM.values(), fontsize=11)
        ax.set_title(PROBLEM[prob], fontsize=13, fontweight="bold")
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("Final optimality gap (log scale, lower is better)", fontsize=11)
    fig.legend(loc="lower center", bbox_to_anchor=(0.5, 0.04), ncol=4, fontsize=11, frameon=False)
    fig.text(0.5, 0.005, "Mean of 30 runs at a budget of 400 replications; error bars are 1 standard error.",
             ha="center", fontsize=9, color="#555555")
    fig.tight_layout(rect=[0, 0.1, 1, 1])
    fig.savefig(out(name), dpi=200, facecolor="white")
    plt.close(fig)


def point_label(problem, text):
    vals = [float(v) for v in ast.literal_eval(text)] if text.strip().startswith("(") else [float(text)]
    if problem == "mm1":
        return f"M/M/1\nmu = {vals[0]:g}"
    return f"Inventory\n(s,S) = ({vals[0]:g},{vals[1]:g})"


def fig_variance(a, c, name):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.0), gridspec_kw={"width_ratios": [3, 1.4]}, sharey=True)
    labels = [point_label(p, s) for p, s in zip(a.problem, a.point)]
    colors = [NAVY if p == "mm1" else ORANGE for p in a.problem]
    axes[0].bar(range(len(a)), a.variance_ratio, color=colors, width=0.6)
    for i, v in enumerate(a.variance_ratio):
        axes[0].text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=10)
    axes[0].set_xticks(range(len(a)))
    axes[0].set_xticklabels(labels, fontsize=9.5)
    axes[0].set_title("Antithetic variates\nvariance of a cost estimate", fontsize=12, fontweight="bold")
    clabels = [f"{PROBLEM[p].split(' ')[0]}\n{PROBLEM[p].split(' ', 1)[1] if ' ' in PROBLEM[p] else ''}" for p in c.problem]
    clabels = ["M/M/1\nmu 8 vs 9", "Inventory\n(7,33) vs (8,34)"]
    axes[1].bar(range(len(c)), c.variance_ratio, color=[NAVY, ORANGE], width=0.5)
    for i, v in enumerate(c.variance_ratio):
        axes[1].text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=10)
    axes[1].set_xticks(range(len(c)))
    axes[1].set_xticklabels(clabels, fontsize=9.5)
    axes[1].set_title("Common random numbers\nvariance of a difference", fontsize=12, fontweight="bold")
    for ax in axes:
        ax.axhline(1.0, color="#C0392B", linestyle="--", lw=1.3)
        ax.set_ylim(0, 1.15)
        ax.grid(axis="y", alpha=0.3)
    axes[0].text(len(a) - 0.5, 1.03, "independent = 1.0", color="#C0392B", ha="right", fontsize=9.5)
    axes[0].set_ylabel("Variance ratio vs independent runs\n(below 1 = less variance)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out(name), dpi=200, facecolor="white")
    plt.close(fig)


def fig_convergence(res, name):
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6), sharex=True)
    for r, prob in enumerate(PROBLEM):
        for c, crn in enumerate([0, 1]):
            ax = axes[r, c]
            for alg in ALGORITHM:
                sub = res[(res.problem == prob) & (res.algorithm == alg) & (res.crn == crn) & (res.antithetic == 0)]
                g = sub.groupby("budget_used")["gap"].agg(["mean", "std", "count"])
                se = g["std"] / np.sqrt(g["count"])
                ax.plot(g.index, g["mean"], color=ALGORITHM_COLOR[alg], lw=2, label=ALGORITHM[alg])
                ax.fill_between(g.index, np.maximum(g["mean"] - se, g["mean"] * 0.05), g["mean"] + se,
                                color=ALGORITHM_COLOR[alg], alpha=0.2)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_title(f"{PROBLEM[prob]} - {'CRN on' if crn else 'CRN off'}", fontsize=12, fontweight="bold")
            ax.grid(alpha=0.3, which="both")
            if c == 0:
                ax.set_ylabel("Mean optimality gap", fontsize=10.5)
            if r == 1:
                ax.set_xlabel("Simulation budget (replications)", fontsize=10.5)
    axes[0, 0].legend(fontsize=10)
    fig.text(0.5, 0.005, "Bands are 1 standard error over 30 runs. Simulated Annealing cools according to the total budget, "
             "so compare the two methods at the end of the run (400).", ha="center", fontsize=9, color="#555555")
    fig.tight_layout(rect=[0, 0.025, 1, 1])
    fig.savefig(out(name), dpi=200, facecolor="white")
    plt.close(fig)


def parse_detail(text):
    d = {}
    for part in str(text).split(";"):
        for sep in ("=", "~"):
            if sep in part:
                k, v = part.split(sep, 1)
                d[k.strip()] = v.strip()
                break
    return d


def tables(val, t2b, t3c, t4, t5):
    rows = []
    for r in t5.itertuples(index=False):
        if r.problem == "mm1":
            rows.append([PROBLEM[r.problem], "service rate mu", "mu in [4.5, 15] (continuous)",
                         f"mu* = {float(ast.literal_eval(r.optimal_x)[0]):.2f}", f"{r.optimal_cost:.2f}",
                         f"{r.sd_per_replication_at_optimum:.2f} ({r.noise_pct_of_cost:.1f}%)"])
        else:
            rows.append([PROBLEM[r.problem], "reorder point s,\norder-up-to level S",
                         f"s in [0, 40], S in [10, 100]\n({int(r.feasible_points):,} integer pairs)",
                         "(s*, S*) = (7, 33)", f"{r.optimal_cost:.2f}",
                         f"{r.sd_per_replication_at_optimum:.2f} ({r.noise_pct_of_cost:.1f}%)"])
    table_png("table1_benchmarks.png",
              ["Process", "Decision variables", "Search space", "Optimum", "Optimal cost", "Noise per replication\n(SD, % of cost)"],
              rows, [0.15, 0.2, 0.26, 0.15, 0.1, 0.14], fontsize=11, row_h=0.8)

    def get(check, item):
        return val[(val.check == check) & (val.item == item)].iloc[0]

    def verdict(ok):
        return "Pass" if bool(ok) else "Flag"

    ka, ks_, ch = get("ks", "Interarrival times"), get("ks", "Service times"), get("chi_square", "Demand per period")
    anti = [get("ks", "Interarrival times (antithetic)"), get("ks", "Service times (antithetic)"),
            get("chi_square", "Demand per period (antithetic)")]
    wt, wh = parse_detail(get("warmup", "typical").detail), parse_detail(get("warmup", "heavy_traffic").detail)
    cm, ci = get("ci_coverage", "mm1"), get("ci_coverage", "inventory_sS")
    rows = [
        ["Input", "K-S test, interarrival times (n = 5000)", f"p = {ka.p_value:.3f}", verdict(ka.passed)],
        ["Input", "K-S test, service times (n = 5000)", f"p = {ks_.p_value:.3f}", verdict(ks_.passed)],
        ["Input", "Chi-square test, Poisson demand (n = 5000)", f"p = {ch.p_value:.3f}", verdict(ch.passed)],
        ["Input", "Same three tests on antithetic (1 - U) streams", "p = " + ", ".join(f"{a.p_value:.3f}" for a in anti),
         verdict(all(a.passed for a in anti))],
        ["Output", "Warm-up (customers), typical traffic, mu = 8",
         f"Welch {wt['welch_customers']}, theory {wt['theory_customers']} (500 used)", verdict(get('warmup', 'typical').passed)],
        ["Output", "Warm-up (customers), heavy traffic, mu = 5",
         f"Welch {wh['welch_customers']}, theory {wh['theory_customers']} (500 used)", verdict(get('warmup', 'heavy_traffic').passed)],
        ["Output", "95% interval covers true cost, M/M/1", f"{cm.statistic:.0%} of 100 intervals", verdict(cm.passed)],
        ["Output", "95% interval covers true cost, inventory", f"{ci.statistic:.0%} of 100 intervals", verdict(ci.passed)],
    ]
    table_png("table2_validation.png", ["Stage", "Check", "Result", "Verdict"], rows,
              [0.09, 0.46, 0.33, 0.12], fontsize=10.5, row_h=0.5, good_col=3)

    sel = t4[t4.setting.isin(["plain", "crn"])].sort_values(["problem", "setting"], ascending=[False, True])
    rows = []
    for r in sel.itertuples(index=False):
        sig = r.p_value < 0.05
        winner = "Simulated Annealing better" if (sig and r.simulated_annealing_gap < r.random_search_gap) else (
            "Random Search better" if sig else "No significant difference")
        rows.append([PROBLEM[r.problem], SETTING_LABEL[r.setting], f"{r.random_search_gap:.4f}",
                     f"{r.simulated_annealing_gap:.4f}", "< 0.0001" if r.p_value < 1e-4 else f"{r.p_value:.2f}", winner])
    rows.sort(key=lambda x: (x[0] != PROBLEM["inventory_sS"], x[1]))
    table_png("table3_algorithm_comparison.png",
              ["Process", "Setting", "Random Search\nfinal gap", "Simulated Annealing\nfinal gap", "p-value", "Verdict"],
              rows, [0.17, 0.12, 0.15, 0.18, 0.11, 0.27], fontsize=11, row_h=0.62, good_col=5)

    rows = [[f"{r.mu:g}", f"{r.utilization:.2f}", f"{r.relaxation_time:.1f}",
             f"{r.customers_for_5_relaxation_times:,.0f}", "Yes" if r.benchmark_warmup_enough else "No - too short"]
            for r in t2b.itertuples(index=False)]
    table_png("backup_a_warmup_theory.png",
              ["Service rate mu", "Utilization", "Relaxation time", "Customers needed\n(5 relaxation times)", "Is 500 customers enough?"],
              rows, [0.18, 0.15, 0.18, 0.25, 0.24], fontsize=11, row_h=0.5, good_col=4)

    rows = []
    for r in t3c.sort_values(["problem", "algorithm"], ascending=[False, True]).itertuples(index=False):
        rows.append([PROBLEM[r.problem], ALGORITHM[r.algorithm], r.setting.replace("crn", "CRN").replace("plain", "Plain").replace("antithetic", "Antithetic"),
                     f"{r.mean_final_gap:.4f} +/- {r.std_err:.4f}", f"{r.change_vs_plain_pct:+.0f}%",
                     "-" if r.setting == "plain" else ("< 0.001" if r.p_value_vs_plain < 1e-3 else f"{r.p_value_vs_plain:.2f}")])
    table_png("backup_b_all_results.png",
              ["Process", "Algorithm", "Setting", "Final gap (mean +/- SE)", "Change vs plain", "p-value"],
              rows, [0.16, 0.22, 0.17, 0.23, 0.12, 0.10], fontsize=10, row_h=0.36)


ASSETS = [
    ("Table 1", "table1_benchmarks.png", "Benchmark problems",
     "Slide 3 - Benchmark problems",
     "Two contrasting problems: a 1-D continuous queue and a 2-D integer inventory. Both have exact optima, so every result is scored against the truth.",
     "Optimal costs come from the closed-form M/M/1 cost and an exact Markov-chain calculation for the inventory."),
    ("Table 2", "table2_validation.png", "Input and output analysis summary",
     "Slide 4 - Simulation tools and analysis (left half)",
     "The simulators are trustworthy: inputs follow their distributions, the warm-up is long enough, and 95% intervals behave as they should.",
     "Antithetic K-S results equal the standard ones by symmetry (the stream is the exact mirror image), so they are not independent evidence."),
    ("Figure 2", "fig2_warmup_heavy_traffic.png", "Welch warm-up analysis (heavy traffic)",
     "Slide 4 - Simulation tools and analysis (right half)",
     "The queue settles to its steady level well before the 500 customers that are discarded. The same file for typical traffic is fig2b_warmup_typical.png.",
     "Near the lowest service rate (mu = 4.5) about 1,359 customers would be needed; see Backup A."),
    ("Figure 1", "fig1_flow_diagram.png", "How a run works",
     "Slide 5 - Algorithms",
     "Algorithms see only noisy simulation output; the exact cost is used only afterwards to score the result.",
     "Use it with a short text description of Random Search and Simulated Annealing."),
    ("Figure 3", "fig3_final_gap.png", "Final gap under each variance-reduction setting",
     "Slide 7 - Variance reduction",
     "CRN cuts the final gap about 10-fold on M/M/1. On inventory its effect is smaller and not significant.",
     "Log scale. Antithetic variates alone help a little, but worsen Random Search on inventory (0.38 to 0.67, p = 0.01)."),
    ("Figure 4", "fig4_variance_ratios.png", "Variance reduction at the estimator level",
     "Slide 7 - Variance reduction (second visual, or a second slide)",
     "Antithetic pairs lower the variance of a cost estimate to 47-88% of the independent value; CRN lowers the variance of a difference to 4-6%.",
     "Measured at fixed test points over 200 seeds with 4 replications per estimate."),
    ("Figure 5", "fig5_convergence.png", "Convergence of the two algorithms",
     "Slide 8 - Results",
     "Both algorithms improve with budget. At the full budget Simulated Annealing is clearly better on inventory; the two tie on M/M/1.",
     "Simulated Annealing's cooling schedule is tied to the total budget, so only the end-of-run point (400) is a fair comparison."),
    ("Table 3", "table3_algorithm_comparison.png", "Algorithm comparison at matched settings",
     "Slide 8 - Results (beside Figure 5) or Slide 9",
     "Inventory: Simulated Annealing wins at every setting (p < 0.0001). M/M/1: no significant difference.",
     "Welch t-tests over 30 runs per algorithm; plain and CRN rows shown, the full set is in the workbook (sheet 6)."),
    ("Backup A", "backup_a_warmup_theory.png", "Warm-up needed by service rate",
     "Backup slide - warm-up limits",
     "A 500-customer warm-up is enough for mu of 5 or more but not at the 4.5 lower bound.",
     "Have ready if asked why 500 customers were discarded."),
    ("Backup B", "backup_b_all_results.png", "All 16 configurations",
     "Backup slide - all results",
     "Every process, algorithm and variance-reduction combination with its change versus plain.",
     "p-values are Welch t-tests against the plain setting for the same process and algorithm."),
]


def assets_pdf(path):
    with PdfPages(path) as pdf:
        fig = plt.figure(figsize=(11, 8.5))
        fig.text(0.5, 0.94, "Presentation assets: where each figure and table goes", ha="center", fontsize=18, fontweight="bold", color=NAVY)
        ax = fig.add_axes([0.04, 0.12, 0.92, 0.74])
        ax.axis("off")
        rows = [[a[0], a[2], a[3], a[1]] for a in ASSETS]
        tbl = ax.table(cellText=rows, colLabels=["Label", "What it is", "Put it on", "Image file (figures/)"],
                       colWidths=[0.09, 0.3, 0.33, 0.28], cellLoc="left", bbox=[0, 0, 1, 1])
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(9.5)
        for (r, c), cell in tbl.get_celld().items():
            cell.set_edgecolor("#C8D1DB")
            if r == 0:
                cell.set_facecolor(NAVY)
                cell.set_text_props(color="white", fontweight="bold")
            else:
                cell.set_facecolor("#EAF1F8" if r % 2 == 0 else "white")
        fig.text(0.04, 0.07, "No visual needed on: Slide 1 (title), Slide 2 (motivation and objectives), Slide 6 (experimental design: "
                 "30 runs, budget 400, 4 replications per evaluation, four variance-reduction settings), Slide 9 (insights and next steps).",
                 fontsize=9.5, wrap=True)
        pdf.savefig(fig)
        plt.close(fig)
        for label, file, title, slide, message, note in ASSETS:
            fig = plt.figure(figsize=(11, 8.5))
            fig.text(0.05, 0.94, f"{label}: {title}", fontsize=18, fontweight="bold", color=NAVY)
            fig.text(0.05, 0.895, f"Place on: {slide}", fontsize=13, color="#C0392B", fontweight="bold")
            ax = fig.add_axes([0.04, 0.27, 0.92, 0.6])
            ax.imshow(plt.imread(os.path.join(FIG, file)))
            ax.axis("off")
            fig.text(0.05, 0.2, "Message:", fontsize=11, fontweight="bold")
            fig.text(0.05, 0.17, "\n".join(textwrap.wrap(message, 115)), fontsize=11, va="top")
            fig.text(0.05, 0.1, "Note:", fontsize=10.5, fontweight="bold", color="#555555")
            fig.text(0.05, 0.075, "\n".join(textwrap.wrap(note, 120)), fontsize=10.5, va="top", color="#555555")
            fig.text(0.95, 0.02, f"Image file: figures/{file}", fontsize=8.5, ha="right", color="#888888")
            pdf.savefig(fig)
            plt.close(fig)


def main():
    res = pd.read_csv("results.csv")
    val = pd.read_csv("validation_results.csv")
    t = lambda n: pd.read_csv(os.path.join("tables", n))
    fig_flow("fig1_flow_diagram.png")
    for src, dst in (("warmup_heavy_traffic.png", "fig2_warmup_heavy_traffic.png"),
                     ("warmup_typical.png", "fig2b_warmup_typical.png")):
        if os.path.exists(out(src)):
            shutil.copyfile(out(src), out(dst))
    fig_final_gap(res, "fig3_final_gap.png")
    fig_variance(t("table3a_antithetic_variance.csv"), t("table3b_crn_difference_variance.csv"), "fig4_variance_ratios.png")
    fig_convergence(res, "fig5_convergence.png")
    tables(val, t("table2b_warmup_theory.csv"), t("table3c_variance_reduction_effect.csv"),
           t("table4_algorithm_comparison.csv"), t("table5_problem_comparison.csv"))
    assets_pdf("presentation_assets.pdf")
    print("figures written to", FIG, "and presentation_assets.pdf")


if __name__ == "__main__":
    main()