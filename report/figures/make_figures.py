"""Generate the report's figure inputs from the repo's real outputs.

Run from anywhere:  python3 report/figures/make_figures.py

Writes into report/figures/generated/:
  shawshank-single.png, shawshank-narrative.png   Figure 1 (cropped app screenshots)
  app-controls.png                                Figure 3 (app with weights and filters)
  weights-k{5,10,20}-{random,single,equal}.csv     Figure 6 (weight-setting sweep, pp vs. single-vector)
  paired-*.csv, latency-*.csv, scaling.csv         Figures 5, 8, 9 (paired results, latency, memory)
  numbers.tex                                     LaTeX macros for every number quoted in the text
  table-methods.tex, table-shawshank.tex          Table II and Table III bodies
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports"
SHOTS = ROOT / "presentation" / "assets" / "screenshots"
OUT = Path(__file__).resolve().parent / "generated"

# Header plus the first row of three result cards, same box for both screenshots.
CROP = (255, 70, 1590, 725)

LABELS = {
    "plot_only": "Plot",
    "themes_only": "Themes",
    "characters_only": "Characters",
    "tone_only": "Tone",
    "narrative_structure_only": "Structure",
    "equal": "Equal",
}


# Label placement for Figure 6, chosen so labels clear neighbouring points.
ANCHORS = {"narrative_structure_only": "south", "tone_only": "north", "equal": "west"}


def load(name: str) -> dict:
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))


def crop_screenshots() -> None:
    for src, dst in [("02-shawshank-single.png", "shawshank-single.png"),
                     ("03-shawshank-narrative.png", "shawshank-narrative.png")]:
        Image.open(SHOTS / src).convert("RGB").crop(CROP).save(OUT / dst, optimize=True)
    # Figure 3: results plus the weights and filters panel; trim the empty margins.
    Image.open(SHOTS / "04-shawshank-themes-filtered.png").convert("RGB").crop(
        (255, 70, 2145, 1320)).save(OUT / "app-controls.png", optimize=True)


def weight_sweep(ev: dict) -> list[dict]:
    """One row per (k, weight setting): narrative minus single-vector, in pp."""
    rows = []
    headline = ev["comparisons"]["single"]
    rows.append({"k": ev["k"], "profile": "equal", **_diffs(headline)})
    for row in ev["sweep"]:
        rows.append({"k": row["k"], "profile": row["profile"], **_diffs(row["versus"]["single"])})
    return rows


def _diffs(versus: dict) -> dict:
    return {
        "colike_pp": versus["co_like_rate"]["mean_difference"] * 100,
        "diversity_pp": versus["genre_diversity"]["mean_difference"] * 100,
    }


def write_sweep(rows: list[dict]) -> None:
    """One CSV per k and point kind, so pgfplots can style each without string filters."""
    for k in sorted({r["k"] for r in rows}):
        for kind in ("random", "single", "equal"):
            with (OUT / f"weights-k{k}-{kind}.csv").open("w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["x", "y", "label", "anchor"])
                for r in rows:
                    if r["k"] == k and _kind(r["profile"]) == kind:
                        writer.writerow([f"{r['colike_pp']:.3f}", f"{r['diversity_pp']:.3f}",
                                         LABELS.get(r["profile"], ""), ANCHORS.get(r["profile"], "west")])


def _kind(profile: str) -> str:
    if profile.startswith("random"):
        return "random"
    return "equal" if profile == "equal" else "single"


BASELINES = [("single", "Single-vector"), ("genre", "Genre overlap"),
             ("popular", "Popularity"), ("random_matched", "Matched random")]


def write_paired(ev: dict) -> None:
    """Figure 5: narrative minus each baseline with 95% CIs, in pp; y = row position."""
    for metric, name in [("co_like_rate", "colike"), ("genre_diversity", "diversity")]:
        with (OUT / f"paired-{name}.csv").open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["y", "x", "lo", "hi", "lx", "label"])
            for position, (key, label) in enumerate(BASELINES):
                c = ev["comparisons"][key][metric]
                mean = c["mean_difference"] * 100
                writer.writerow([len(BASELINES) - position, f"{mean:.3f}",
                                 f"{mean - c['ci_low'] * 100:.3f}", f"{c['ci_high'] * 100 - mean:.3f}",
                                 f"{c['ci_high'] * 100:.3f}", label])


def write_cost(bench: dict, load_report: dict) -> None:
    """Figures 8 and 9: p95 latency at the real catalog, and vector memory by catalog size."""
    lat = bench["latency_k10"]
    with (OUT / "latency-inproc.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["y", "x", "label"])
        for position, (key, label) in enumerate([("single", "Single-vector"),
                                                 ("multi_equal_weights", "Narrative (equal)"),
                                                 ("multi_random_weights", "Narrative (random)")]):
            writer.writerow([3 - position, f"{lat[key]['p95_ms']:.3f}", label])
    with (OUT / "latency-http.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["y", "x", "label"])
        for position, (mode, label) in enumerate([("single", "Single-vector"), ("multi", "Narrative")]):
            writer.writerow([2 - position, f"{load_p95(load_report, mode):.2f}", label])
    with (OUT / "scaling.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["films", "total_mb", "single_mb", "multi_p95_ms", "synthetic"])
        for row in bench["scaling"]:
            writer.writerow([row["movies"] / 1000, f"{row['vector_mb']:.2f}", f"{row['vector_mb'] / 6:.2f}",
                             f"{row['multi_random_p95_ms']:.3f}", int(row["source"] == "synthetic")])


def write_numbers(ev: dict, bench: dict, load_report: dict, build: dict, rows: list[dict]) -> None:
    """Every number the text quotes, as a macro, so prose and reports cannot drift apart."""
    comp = ev["comparisons"]
    methods = ev["methods"]
    lat = bench["latency_k10"]
    mem = bench["memory"]
    budget = bench["budget"]
    beat = sum(1 for r in rows if r["colike_pp"] > 0)

    def pp(v: float, digits: int = 2) -> str:
        return f"{v * 100:+.{digits}f}".replace("-", "$-$")

    def pct(v: float) -> str:
        return f"{v * 100:.1f}"

    def holm(v: float) -> str:
        return "$<$0.001" if v < 0.001 else f"{v:.3f}"

    macros = {
        "nFilms": f"{ev['movies']:,}",
        "nQueries": str(ev["queries_requested"]),
        "minOverlap": str(ev["min_overlap"]),
        "nCells": str(len(rows)),
        "nCellsBeat": str(beat),
        "vsSingleColike": pp(comp["single"]["co_like_rate"]["mean_difference"]),
        "vsSingleColikeLo": pp(comp["single"]["co_like_rate"]["ci_low"]),
        "vsSingleColikeHi": pp(comp["single"]["co_like_rate"]["ci_high"]),
        "vsSingleColikeP": holm(comp["single"]["co_like_rate"]["p_value_holm"]),
        "vsSingleDiv": pp(comp["single"]["genre_diversity"]["mean_difference"]),
        "vsGenreColike": pp(comp["genre"]["co_like_rate"]["mean_difference"]),
        "vsGenreColikeP": holm(comp["genre"]["co_like_rate"]["p_value_holm"]),
        "vsGenreDiv": pp(comp["genre"]["genre_diversity"]["mean_difference"], 1),
        "vsPopColike": pp(comp["popular"]["co_like_rate"]["mean_difference"]),
        "vsRandColike": pp(comp["random_matched"]["co_like_rate"]["mean_difference"]),
        "popColike": pct(methods["popular"]["co_like_rate"]["mean"]),
        "singleColike": pct(methods["single"]["co_like_rate"]["mean"]),
        "latSingle": f"{lat['single']['p95_ms']:.3f}",
        "latMulti": f"{lat['multi_equal_weights']['p95_ms']:.3f}",
        "httpSingle": f"{load_p95(load_report, 'single'):.2f}",
        "httpMulti": f"{load_p95(load_report, 'multi'):.2f}",
        "memSingle": f"{mem['single_vectors_mb']:.1f}",
        "memNarr": f"{mem['narrative_vectors_mb']:.1f}",
        "memTotal": f"{budget['measured_total_vectors_mb']:.1f}",
        "maxFilms": f"{budget['largest_catalog_within_memory']:,}",
        "encodeMsPerFilm": f"{build['narrative_ms_per_film']:.2f}",
    }
    lines = ["% Generated by report/figures/make_figures.py from reports/*.json. Do not edit."]
    lines += [f"\\newcommand{{\\{name}}}{{{value}}}" for name, value in macros.items()]
    (OUT / "numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_p95(report: dict, mode: str) -> float:
    """p95 latency at the highest offered rate for one mode."""
    runs = [r for r in report["results"] if r["mode"] == mode]
    top = max(runs, key=lambda r: r["offered_rps"])
    return top["latency"]["p95_ms"]


METHOD_ROWS = [
    ("multi", "Narrative (equal weights)"),
    ("single", "Single-vector"),
    ("genre", "Genre overlap"),
    ("popular", "Popularity"),
    ("random_matched", "Matched random"),
]


def tex_escape(value: str) -> str:
    return value.replace("&", "\\&").replace("%", "\\%").replace("#", "\\#").replace("_", "\\_")


def write_tables(ev: dict, samples: list[dict]) -> None:
    """Table II (per-method means) and Table III (Shawshank top 5) as LaTeX table bodies."""
    lines = []
    for key, name in METHOD_ROWS:
        m = ev["methods"][key]
        row = [name,
               f"{m['co_like_rate']['mean'] * 100:.1f}",
               f"{m['genre_intra_list_diversity']['mean'] * 100:.1f}" if isinstance(m['genre_intra_list_diversity'], dict)
               else f"{m['genre_intra_list_diversity'] * 100:.1f}",
               f"{m['mean_unique_genres_per_list']:.1f}",
               f"{m['recommendation_coverage'] * 100:.0f}"]
        if key == "multi":
            row[0] = "\\textbf{" + row[0] + "}"
        lines.append(" & ".join(row) + " \\\\")
    (OUT / "table-methods.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    sample = next(s for s in samples if s["seed"]["title"] == "The Shawshank Redemption")
    single = sample["recommendations"]["single"][:5]
    multi = sample["recommendations"]["multi"][:5]
    lines = []
    for rank, (a, b) in enumerate(zip(single, multi), start=1):
        lines.append(f"{rank} & {tex_escape(a['title'])} ({a['year']}) & {tex_escape(b['title'])} ({b['year']}) \\\\")
    (OUT / "table-shawshank.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    ev = load("evaluation.json")
    rows = weight_sweep(ev)
    crop_screenshots()
    samples = load("output_samples.json")
    write_tables(ev, samples if isinstance(samples, list) else samples["samples"])
    write_sweep(rows)
    write_paired(ev)
    bench = load("reconstruction_benchmark.json")
    write_cost(bench, load("loadtest.json"))
    write_numbers(ev, bench, load("loadtest.json"),
                  load("movie_embeddings.build.json"), rows)
    print(f"wrote {sorted(p.name for p in OUT.iterdir())}")


if __name__ == "__main__":
    main()
