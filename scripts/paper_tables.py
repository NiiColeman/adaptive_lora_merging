"""The paper's Tables 1-3, typeset like the paper, from results/<name>/<dataset>/seed*/results.json;
the benchmarks the paper does not have (DomainNet, class-incremental) get tables in the same layout.

    python scripts/paper_tables.py [results/<name>]     # writes results/<name>/tables/table<N>.{tex,pdf,png}

Accuracies are mean ± standard deviation over all (seed, domain) final accuracies, as in the paper;
the weights and accuracies of the evolution tables are means over seeds. Needs pdflatex (booktabs,
multirow, caption, standalone) and, for the PNGs, pdftoppm.
"""
import json
import shutil
import statistics as st
import subprocess
import sys
from pathlib import Path

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "results" / "main"
METHODS = {"task_arithmetic": "Task Arithmetic", "ties": "TIES", "dare_ties": "DARE TIES"}
NAMES = {"art_painting": "Art"}
RUNS = "The results are obtained by averaging the accuracies across 3 different runs"
SETUP = ("ViT-B/16, one LoRA adapter per domain and one classifier shared by all domains; "
         "$\\pm$ is the standard deviation over runs and domains.")


def load(root):
    runs = {}
    for path in sorted(root.glob("*/seed*/results.json")):
        run = json.loads(path.read_text())
        runs.setdefault(run["config"]["data"]["name"], []).append(run)
    return runs


def grid(run, setting, method):
    kind = "fixed" if setting.startswith("W=") else "adaptive"
    return run[kind].get(setting, {}).get(method)


def cell(runs, setting, method):
    finals = [a for r in runs if grid(r, setting, method) for a in grid(r, setting, method)[-1]]
    return f"{st.mean(finals):.2f} $\\pm$ {st.pstdev(finals):.2f}" if finals else "--"


def header(setting):
    if setting.startswith("W="):
        return f"W = {setting[2:]}"
    return f"$b_{{\\max}} = {float(setting.split('b_max=')[1]):.1f}$"


def accuracy_table(benchmarks, groups, corner):
    """Rows: benchmark x merge. `groups`: [(group title, [settings])], one column per setting."""
    settings = [s for _, columns in groups for s in columns]
    spans, rules, start = [], [], 3
    for title, columns in groups:
        spans.append(f"\\multicolumn{{{len(columns)}}}{{c}}{{\\textit{{{title}}}}}")
        rules.append(f"\\cmidrule(lr){{{start}-{start + len(columns) - 1}}}")
        start += len(columns)
    lines = [f"\\begin{{tabular}}{{ll{'c' * len(settings)}}}", "\\toprule",
             f"\\multicolumn{{2}}{{l}}{{\\textit{{{corner}}}}} & " + " & ".join(spans) + " \\\\",
             "".join(rules),
             " & \\textbf{Merging Algorithm} & " + " & ".join(header(s) for s in settings) + " \\\\"]
    for name, runs in benchmarks:
        lines.append("\\midrule")
        for i, (method, label) in enumerate(METHODS.items()):
            first = f"\\multirow{{3}}{{*}}{{{name}}}" if i == 0 else ""
            lines.append(f"{first} & {label} & " + " & ".join(cell(runs, s, method) for s in settings) + " \\\\")
    return "\n".join(lines + ["\\bottomrule", "\\end{tabular}"])


def side_by_side_table(benchmarks, settings, corner):
    """Paper Table 2: rows are merges, one column group per benchmark."""
    n = len(settings)
    lines = [f"\\begin{{tabular}}{{l{'c' * n * len(benchmarks)}}}", "\\toprule",
             f"\\textit{{{corner}}} & " + " & ".join(f"\\multicolumn{{{n}}}{{c}}{{{name}}}" for name, _ in benchmarks) + " \\\\",
             "".join(f"\\cmidrule(lr){{{2 + k * n}-{1 + (k + 1) * n}}}" for k in range(len(benchmarks))),
             "\\textbf{Merging Algorithm} & " + " & ".join(header(s) for _ in benchmarks for s in settings) + " \\\\",
             "\\midrule"]
    for method, label in METHODS.items():
        lines.append(f"{label} & " + " & ".join(cell(runs, s, method) for _, runs in benchmarks for s in settings) + " \\\\")
    return "\n".join(lines + ["\\bottomrule", "\\end{tabular}"])


def evolution_table(runs, setting, method):
    """Paper Table 3: the learned weights and the accuracy on every domain after each experience."""
    domains = [NAMES.get(d, d.replace("_", " ").capitalize()) for d in runs[0]["domains"]]
    n = len(domains)
    b_max = float(setting.split("b_max=")[1])
    lines = [f"\\begin{{tabular}}{{c|{'c' * n}|{'c' * n}}}", "\\toprule",
             f"\\multirow{{2}}{{*}}{{Experience}} & \\multicolumn{{{n}}}{{c|}}{{Adapter Weights ($b_{{\\max}} = {b_max:.1f}$)}}"
             f" & \\multicolumn{{{n}}}{{c}}{{Domain Accuracy (\\%)}} \\\\",
             " & " + " & ".join(domains) + " & " + " & ".join(domains) + " \\\\", "\\midrule"]
    for k in range(n):
        alphas = [f"{st.mean(r['adaptive'][setting]['alphas'][k][i] for r in runs):.2f}" for i in range(k + 1)]
        accs = [f"{st.mean(r['adaptive'][setting][method][k][i] for r in runs):.2f}" for i in range(k + 1)]
        dash = ["--"] * (n - k - 1)
        lines.append(f"{k + 1} & " + " & ".join(alphas + dash) + " & " + " & ".join(accs + dash) + " \\\\")
    return "\n".join(lines + ["\\bottomrule", "\\end{tabular}"])


def write(out, number, caption, tabular):
    tex = out / f"table{number}.tex"
    tex.write_text("\n".join([
        "\\documentclass[border=6pt]{standalone}",
        "\\usepackage[T1]{fontenc}", "\\usepackage{times}", "\\usepackage{amsmath}",
        "\\usepackage{booktabs}", "\\usepackage{multirow}", "\\usepackage{caption}",
        "\\captionsetup{font=small,labelfont=bf,justification=justified,singlelinecheck=false}",
        "\\newsavebox{\\tablebox}",
        "\\begin{document}", f"\\setcounter{{table}}{{{number - 1}}}",
        "\\begin{lrbox}{\\tablebox}\\small", tabular, "\\end{lrbox}",
        "\\begin{minipage}{\\wd\\tablebox}", f"\\captionof{{table}}{{{caption}}}", "\\usebox{\\tablebox}",
        "\\end{minipage}", "\\end{document}", ""]))
    done = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", f"-output-directory={out}", str(tex)],
                          capture_output=True, text=True)
    if done.returncode:
        sys.exit(f"pdflatex failed on {tex}:\n{done.stdout[-2000:]}")
    if shutil.which("pdftoppm"):
        subprocess.run(["pdftoppm", "-r", "200", "-png", "-singlefile", str(out / f"table{number}.pdf"),
                        str(out / f"table{number}")], check=True)
    for suffix in (".aux", ".log"):
        (out / f"table{number}{suffix}").unlink(missing_ok=True)
    print(f"wrote {out / f'table{number}.pdf'}")


def main():
    runs = load(ROOT)
    out = ROOT / "tables"
    out.mkdir(exist_ok=True)
    number = 0
    dil = [(name, runs[name]) for name in ("PACS", "OfficeHome") if name in runs]
    if dil:
        number += 1
        write(out, number,
              "Average accuracies (\\%, $\\uparrow$) on PACS and OfficeHome. W indicates the value of the fixed "
              "coefficient for each adapter, while $b_{\\max}$ is the maximum possible bias. We used 1 sample per "
              f"class (SPC) to learn the adaptive coefficients. {RUNS}. {SETUP}",
              accuracy_table(dil, [("Fixed Coefficients", ["W=1", "W=3", "W=5"]),
                                   ("Adaptive Coefficients", [f"SPC=1,b_max={b}" for b in (1.0, 3.0, 5.0)])], "SPC = 1"))
        number += 1
        write(out, number,
              f"Average accuracies (\\%, $\\uparrow$) on PACS and OfficeHome. We used 5 samples per class (SPC) to "
              f"learn the adaptive coefficients. {RUNS}. {SETUP}",
              side_by_side_table(dil, [f"SPC=5,b_max={b}" for b in (1.0, 3.0, 5.0)], "SPC = 5"))
    if "PACS" in runs:
        number += 1
        write(out, number,
              "Results on PACS when merging with TIES and our proposal. Results were obtained using 5 samples per "
              "class and $b_{\\max} = 3$. Experiences represent the sequential addition of domains. Dashes (--) "
              "indicate the domain has not yet been added. Means over 3 runs; one classifier shared by all domains.",
              evolution_table(runs["PACS"], "SPC=5,b_max=3.0", "ties"))
    if "DomainNet" in runs:
        number += 1
        write(out, number,
              "Average accuracies (\\%, $\\uparrow$) on DomainNet (6 domains, 345 classes, official splits), with 1 "
              f"and 5 samples per class (SPC) to learn the adaptive coefficients. {RUNS}. {SETUP}",
              accuracy_table([("DomainNet", runs["DomainNet"])],
                             [("Fixed Coefficients", ["W=1"]),
                              ("Adaptive Coefficients, SPC = 1", ["SPC=1,b_max=1.0", "SPC=1,b_max=3.0"]),
                              ("Adaptive Coefficients, SPC = 5", ["SPC=5,b_max=1.0", "SPC=5,b_max=3.0"])], ""))
        number += 1
        write(out, number,
              "Results on DomainNet when merging with Task Arithmetic and our proposal, with 5 samples per class and "
              "$b_{\\max} = 3$. Experiences represent the sequential addition of domains. Means over 3 runs.",
              evolution_table(runs["DomainNet"], "SPC=5,b_max=3.0", "task_arithmetic"))
    cil = [(name, runs[name]) for name in ("CIFAR-100", "ImageNet-R") if name in runs]
    if cil:
        number += 1
        write(out, number,
              "Average accuracies (\\%, $\\uparrow$) in class-incremental learning: CIFAR-100 and ImageNet-R split into "
              f"10 tasks with disjoint classes. We used 1 sample per class (SPC) to learn the adaptive coefficients. "
              f"{RUNS}. {SETUP.replace('per domain', 'per task').replace('all domains', 'all tasks').replace('runs and domains', 'runs and tasks')}",
              accuracy_table(cil, [("Fixed Coefficients", ["W=1", "W=3", "W=5"]),
                                   ("Adaptive Coefficients", [f"SPC=1,b_max={b}" for b in (1.0, 3.0, 5.0)])], "SPC = 1"))


if __name__ == "__main__":
    main()
