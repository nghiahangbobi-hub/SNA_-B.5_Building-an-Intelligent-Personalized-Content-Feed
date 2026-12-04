"""Render degree CCDFs from the verified model SNA tables, including isolate rates."""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path


def render(input_dir, output_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if output_dir.exists():
        raise ValueError("output directory must be new")
    with (input_dir / "degree_distribution.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    with (input_dir / "summary.csv").open(encoding="utf-8", newline="") as handle:
        summaries = {(row["split"], row["graph"]): row for row in csv.DictReader(handle)}
    histograms = {}
    for row in rows:
        key = row["split"], row["graph"]
        histograms.setdefault(key, Counter())[int(row["degree"])] += int(row["node_count"])
    graphs, splits = ("G1", "G2", "G3", "G5"), ("validation", "test")
    if set(histograms) != {(split, graph) for split in splits for graph in graphs}:
        raise ValueError("expected all eight validation/test scoring graphs")
    for key, counts in histograms.items():
        if sum(counts.values()) != int(summaries[key]["nodes"]):
            raise ValueError(f"{key}: node counts do not match")
        if counts[0] != int(summaries[key]["isolated_nodes"]):
            raise ValueError(f"{key}: isolate counts do not match")
        if sum(degree * count for degree, count in counts.items()) != 2 * int(summaries[key]["undirected_edges"]):
            raise ValueError(f"{key}: degrees do not match edge counts")

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "svg.fonttype": "none"})
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.subplots_adjust(top=.84, bottom=.16, left=.09, right=.97, hspace=.38, wspace=.25)
    colors = {"validation": "#2563a6", "test": "#c96117"}
    titles = {"G1": "G1 · R1", "G2": "G2 · R4", "G3": "G3 · R2 + R5", "G5": "G5 · R1–R5"}
    max_degree = max(max(counts) for counts in histograms.values())
    checks = {}
    for axis, graph in zip(axes.flat, graphs):
        isolates = []
        for split in splits:
            counts = histograms[split, graph]
            n = sum(counts.values())
            positive = sorted(degree for degree in counts if degree > 0)
            cumulative, total = {}, 0
            for degree in reversed(positive):
                total += counts[degree]
                cumulative[degree] = total / n
            probabilities = [cumulative[degree] for degree in positive]
            if not all(a >= b for a, b in zip(probabilities, probabilities[1:])):
                raise ValueError("CCDF must be nonincreasing")
            axis.plot(positive, probabilities, color=colors[split], label=split.capitalize(),
                      linewidth=1.6, linestyle="--" if split == "validation" else "-")
            isolates.append(f"{split.capitalize()}: {counts[0] / n:.2%}")
            checks[f"{split}/{graph}"] = dict(nodes=n, isolated_nodes=counts[0],
                                              ccdf_at_one=(n-counts[0])/n, max_degree=max(positive))
        axis.set(xscale="log", yscale="log", xlim=(1, max_degree * 1.15), ylim=(1e-6, 1.15),
                 title=titles[graph], xlabel="Bậc k", ylabel="Tỷ lệ node có bậc ≥ k")
        axis.grid(which="major", alpha=.25)
        axis.text(.035, .06, "Node cô lập\n" + "\n".join(isolates), transform=axis.transAxes,
                  fontsize=9, va="bottom", bbox=dict(facecolor="white", edgecolor="#d9dfe5", alpha=.95))
    fig.suptitle("Phân phối bậc của đồ thị dùng khi chấm điểm", fontsize=17, y=.97)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(.53, .93), frameon=False)
    fig.text(.09, .065, "Chiếu vô hướng, gộp cạnh trùng/ngược chiều và bỏ self-loop. Mẫu số gồm toàn bộ node, kể cả node cô lập.", fontsize=9)
    fig.text(.09, .037, "Trục log không hiển thị bậc 0; tỷ lệ node cô lập được ghi riêng. Nguồn: results/sna_models/*.csv.", fontsize=9)
    output_dir.mkdir(parents=True)
    for extension in ("png", "svg"):
        fig.savefig(output_dir / f"degree_ccdf.{extension}", dpi=180, facecolor="white")
    plt.close(fig)
    manifest = dict(
        plot="degree complementary cumulative distribution P(D >= k), k >= 1",
        denominator="all active model nodes, including isolates", phase="score",
        matplotlib=matplotlib.__version__, checks=checks,
        inputs={name: hashlib.sha256((input_dir / name).read_bytes()).hexdigest()
                for name in ("degree_distribution.csv", "summary.csv")},
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        artifacts={name: hashlib.sha256((output_dir / name).read_bytes()).hexdigest()
                   for name in ("degree_ccdf.png", "degree_ccdf.svg")},
    )
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(output_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("results/sna_models"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/sna_models/figures"))
    args = parser.parse_args()
    render(args.input_dir, args.output_dir)


if __name__ == "__main__":
    main()
