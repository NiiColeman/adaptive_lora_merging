"""Results of one setup from results/<name>/<dataset>/seed*/results.json, as continual-learning grids.

    python scripts/summarize.py [results/<name>] [--setting S] [--paper]

For each dataset, one grid per merge: row k is the merged model after learning domain k, tested on
domains 1..k (mean over seeds), with the row average; for learned coefficients, also the grid of
the α given to each domain's adapter. Average forgetting is, for each domain but the
last, its best accuracy before the last step minus its final accuracy, averaged over those domains
and the seeds. A table of every setting follows: final average accuracy (forgetting).

--setting picks the grids' setting: SPC=<s>,b_max=<b> (learned coefficients; default SPC=1,b_max=3.0)
or W=<w> (fixed weights). --paper prints the paper's Tables 1-3 next to ours instead.
"""
import argparse
import json
import statistics as st
from pathlib import Path

METHODS = {"task_arithmetic": "Task Arithmetic", "ties": "TIES", "dare_ties": "DARE TIES"}
TABLE1 = ["W=1", "W=3", "W=5", "SPC=1,b_max=1.0", "SPC=1,b_max=3.0", "SPC=1,b_max=5.0"]
TABLE2 = ["SPC=5,b_max=1.0", "SPC=5,b_max=3.0", "SPC=5,b_max=5.0"]
PAPER = {  # Tables 1 and 2: one row per merge, in the order TABLE1 + TABLE2
    "PACS": {"task_arithmetic": [29.19, 11.38, 13.34, 76.48, 29.72, 17.84, 77.88, 30.64, 18.01],
             "ties": [82.42, 25.19, 16.14, 62.62, 82.62, 80.44, 61.61, 82.84, 81.63],
             "dare_ties": [20.37, 42.58, 63.25, 16.42, 20.41, 25.02, 16.35, 20.18, 24.51]},
    "OfficeHome": {"task_arithmetic": [1.83, 1.50, 1.77, 42.09, 2.17, 1.58, 58.91, 42.61, 13.25],
                   "ties": [66.83, 2.17, 2.16, 24.88, 62.95, 62.74, 18.29, 25.26, 40.29],
                   "dare_ties": [2.65, 13.50, 34.12, 1.68, 2.72, 3.18, 1.61, 1.69, 1.83]},
}
TABLE3 = {  # PACS, TIES, five samples per class, b_max = 3
    "alphas": [[1.09], [0.94, 1.08], [0.88, 1.05, 1.01], [0.85, 1.07, 1.02, 0.86]],
    "accuracy": [[100.00], [98.98, 90.36], [96.05, 86.60, 85.19], [97.72, 80.72, 76.23, 87.40]],
}


def describe(setting):
    if setting.startswith("W="):
        return f"fixed weights W = {setting[2:]}"
    spc, b_max = (part.split("=")[1] for part in setting.split(","))
    return f"learned coefficients, {spc} sample{'s' * (spc != '1')} per class, b_max = {float(b_max):g}"


def accuracies(run, setting, method):
    """The accuracy grid of a setting (row k: domains 1..k after learning domain k), or None."""
    kind = "fixed" if setting.startswith("W=") else "adaptive"
    return run[kind].get(setting, {}).get(method)


def forgetting(grid):
    """Average over domains 1..T-1 of (best accuracy before the last step - final accuracy)."""
    final = grid[-1]
    return st.mean(max(row[j] for row in grid[j:-1]) - final[j] for j in range(len(final) - 1))


def triangle(grids, domains, digits, average):
    """A lower-triangular grid (mean over seeds): row k after learning domain k, columns domains 1..k."""
    lines = ["| After learning | " + " | ".join(domains) + " |" + " Avg |" * average,
             "|---" * (len(domains) + 1 + average) + "|"]
    for k, name in enumerate(domains):
        row = [st.mean(g[k][j] for g in grids) for j in range(k + 1)]
        lines.append(f"| {name} | " + " | ".join(f"{a:.{digits}f}" for a in row) + " |" * (len(domains) - k)
                     + f" {st.mean(row):.{digits}f} |" * average)
    return "\n".join(lines)


def grid_table(runs, setting, method):
    grids = [g for g in (accuracies(r, setting, method) for r in runs) if g]
    return (triangle(grids, runs[0]["domains"], 1, True)
            + f"\n\nAverage forgetting: {st.mean(forgetting(g) for g in grids):.1f}")


def coefficient_table(runs, setting):
    """The learned α of every domain after each step (the same α weight all three merges)."""
    grids = [r["adaptive"][setting]["alphas"] for r in runs]
    final = [st.mean(g[-1][j] for g in grids) for j in range(len(runs[0]["domains"]))]
    order = sorted(zip(final, runs[0]["domains"]), reverse=True)
    alone = [st.mean(r["individual"][j] for r in runs) for j in range(len(runs[0]["domains"]))]
    return (triangle(grids, runs[0]["domains"], 2, False)
            + "\n\nAfter the last domain, highest to lowest α: " + ", ".join(f"{d} {a:.2f}" for a, d in order)
            + "\nEach domain's adapter alone, on that domain: "
            + ", ".join(f"{d} {a:.1f}" for d, a in zip(runs[0]["domains"], alone)))


def overview(runs):
    lines = ["| Setting | " + " | ".join(METHODS.values()) + " |", "|---" * (len(METHODS) + 1) + "|"]
    for setting in TABLE1 + TABLE2:
        cells = []
        for method in METHODS:
            grids = [g for g in (accuracies(r, setting, method) for r in runs) if g]
            cells.append(f"{st.mean(st.mean(g[-1]) for g in grids):.1f} ({st.mean(forgetting(g) for g in grids):.1f})"
                         if grids else "-")
        lines.append(f"| {describe(setting)} | " + " | ".join(cells) + " |")
    individual = st.mean(a for r in runs for a in r["individual"])
    lines.append(f"\nEach adapter alone on its own domain (no merging, no forgetting): {individual:.1f}")
    return "\n".join(lines)


def grids(runs, name, setting):
    print(f"## {name} (seeds {', '.join(str(r['seed']) for r in runs)})\n")
    for method, label in METHODS.items():
        print(f"### {label}, {describe(setting)}\n\n{grid_table(runs, setting, method)}\n")
    if not setting.startswith("W="):
        print(f"### Learned coefficients α ({describe(setting).replace('learned coefficients, ', '')})\n\n"
              f"{coefficient_table(runs, setting)}\n")
    print(f"### Every setting: final average accuracy (average forgetting)\n\n{overview(runs)}\n")


def paper_cell(runs, setting, method, paper):
    finals = [g[-1] for g in (accuracies(r, setting, method) for r in runs) if g]
    pooled = [a for row in finals for a in row]
    return f"{st.mean(pooled):.2f} ± {st.pstdev(pooled):.2f} ({paper:.2f})" if pooled else "-"


def paper_table(runs, name, settings, offset):
    header = [s.split(",")[-1].replace("=", " = ") for s in settings]
    lines = ["| Merge | " + " | ".join(header) + " |", "|---" * (len(settings) + 1) + "|"]
    for method, label in METHODS.items():
        paper = PAPER[name][method][offset:offset + len(settings)]
        lines.append(f"| {label} | " + " | ".join(paper_cell(runs, s, method, p) for s, p in zip(settings, paper)) + " |")
    return "\n".join(lines)


def paper_tables(runs, name):
    """Tables 1-2 (± over seeds x domains, the paper in brackets) and, for PACS, Table 3."""
    print(f"## {name} (seeds {', '.join(str(r['seed']) for r in runs)}): ours ± sd over seeds × domains, "
          "the paper in brackets\n")
    print("Table 1, one sample per class:\n\n" + paper_table(runs, name, TABLE1, 0) + "\n")
    print("Table 2, five samples per class:\n\n" + paper_table(runs, name, TABLE2, len(TABLE1)) + "\n")
    setting = "SPC=5,b_max=3.0"
    if name != "PACS" or not all(setting in r["adaptive"] for r in runs):
        return
    domains = runs[0]["domains"]
    print("Table 3: PACS, TIES, five samples per class, b_max = 3 (mean over seeds; the paper in brackets)\n")
    print("| Domains learned | " + " | ".join(f"α {d}" for d in domains) + " | "
          + " | ".join(f"acc. {d}" for d in domains) + " |")
    print("|---" * (2 * len(domains) + 1) + "|")
    for k in range(len(domains)):
        cells = []
        for key, values in [("alphas", TABLE3["alphas"][k]), ("ties", TABLE3["accuracy"][k])]:
            ours = [st.mean(r["adaptive"][setting][key][k][i] for r in runs) for i in range(k + 1)]
            cells += [f"{o:.2f} ({p:.2f})" for o, p in zip(ours, values)] + ["–"] * (len(domains) - k - 1)
        print(f"| {k + 1} | " + " | ".join(cells) + " |")
    print()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", nargs="?", type=Path, default=Path(__file__).resolve().parents[1] / "results" / "main")
    parser.add_argument("--setting", default="SPC=1,b_max=3.0")
    parser.add_argument("--paper", action="store_true")
    args = parser.parse_args()

    runs = {}
    for path in sorted(args.root.glob("*/seed*/results.json")):
        run = json.loads(path.read_text())
        runs.setdefault(run["config"]["data"]["name"], []).append(run)
    if not runs:
        raise SystemExit(f"no results in {args.root}")
    print(f"# {args.root.name}\n")
    for name, rs in runs.items():
        if not args.paper:
            grids(rs, name, args.setting)
        elif name in PAPER:
            paper_tables(rs, name)


if __name__ == "__main__":
    main()
