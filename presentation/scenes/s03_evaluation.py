"""Section 3: how we evaluated, quality results, the weight trade-off, systems cost, examples.

Render:  uv run manim -qh scenes/s03_evaluation.py EvaluationMethodSlide QualityResultsSlide \
             TradeoffSlide CostSlide CasesSlide
"""
from manim import (
    DOWN, LEFT, RIGHT, UP, UL, UR, DL, Circle, Dot, Line, DashedLine, Rectangle, VGroup,
)

from deck import (
    CONTENT_WIDTH, LEFT_X, RIGHT_X, DeckSlide, benchmark, bullets, caption, evaluation,
    loadtest, panel, paragraph, place_top_left, pp, samples, table, text,
)
from style import (
    ACCENT, BAD, BODY_SIZE, CAPTION_SIZE, FG, GOOD, MUTED, OTHER, PANEL, RULE, SECONDARY,
    SMALL_SIZE, UNSURE,
)

BASELINE_NAMES = {
    "single": "Single-vector",
    "genre": "Genre overlap",
    "popular": "Popularity",
    "random_matched": "Random (matched)",
}


def _verdict_color(cell: dict) -> str:
    if cell["p_value_holm"] is None or cell["p_value_holm"] >= 0.05:
        return UNSURE
    return GOOD if cell["mean_difference"] > 0 else BAD


def _forest(metric: str, heading: str, span: tuple[float, float], width: float = 4.0,
            show_labels: bool = True) -> VGroup:
    """Paired differences (narrative minus baseline) with 95% CIs, in percentage points."""
    low, high = span
    label_w = 2.4 if show_labels else 0.0
    row_h = 0.62
    scale = width / (high - low)

    def x_of(value_pp: float) -> float:
        return label_w + (value_pp - low) * scale

    comparisons = evaluation()["comparisons"]
    rows = VGroup()
    for index, (key, name) in enumerate(BASELINE_NAMES.items()):
        cell = comparisons[key][metric]
        y = -index * row_h
        color = _verdict_color(cell)
        lo, hi, mid = (cell["ci_low"] * 100, cell["ci_high"] * 100, cell["mean_difference"] * 100)
        ci = Line([x_of(lo), y, 0], [x_of(hi), y, 0], color=color, stroke_width=5)
        point = Dot([x_of(mid), y, 0], radius=0.075, color=color)
        value = text(f"{mid:+.1f}", CAPTION_SIZE, color, bold=True)
        value.move_to([x_of(high) + 0.85, y, 0], aligned_edge=RIGHT)
        row = VGroup(ci, point, value)
        if show_labels:
            row.add(text(f"vs {name}", CAPTION_SIZE + 1, FG).move_to([0, y, 0], aligned_edge=LEFT))
        rows.add(row)
    bottom = -(len(BASELINE_NAMES) - 1) * row_h - 0.45
    zero = DashedLine([x_of(0), 0.4, 0], [x_of(0), bottom, 0], color=MUTED, stroke_width=1.5, dash_length=0.06)
    axis = Line([x_of(low), bottom, 0], [x_of(high), bottom, 0], color=RULE, stroke_width=1.5)
    ticks = VGroup()
    step = 20 if high - low > 60 else 10
    tick = int(low // step * step)
    while tick <= high:
        if tick >= low:
            ticks.add(text(f"{tick:+d}" if tick else "0", CAPTION_SIZE - 2, MUTED).next_to([x_of(tick), bottom, 0], DOWN, buff=0.1))
        tick += step
    unit = text("pp, narrative − baseline", CAPTION_SIZE - 2, MUTED)
    unit.next_to(ticks, DOWN, buff=0.12).align_to(axis, LEFT)
    title = text(heading, SMALL_SIZE, FG, bold=True)
    body = VGroup(zero, axis, rows, ticks, unit)
    title.move_to([x_of(low), 0.95, 0], aligned_edge=DL)
    return VGroup(title, body)


class EvaluationMethodSlide(DeckSlide):
    title = "How we evaluated"
    notes = """
    Christian. Two offline metrics from MovieLens ratings. Co-like rate: of the
    people who loved the reference film, what share also loved the
    recommendation. Diversity: how different the genres in a list are.
    Four baselines. Every comparison is paired on the same 200 query films,
    with bootstrap confidence intervals and a Holm correction.
    Say up front: this replaces the blind rating we proposed; we did not run a user study.
    """

    def build(self):
        ev = evaluation()
        like = ev["like_threshold"]
        left = VGroup(
            text("Metrics", BODY_SIZE, ACCENT, bold=True),
            bullets([
                f"Relevance (co-like rate): share of viewers who rated the reference film ≥ {like:.0f}/5 "
                f"and also rated the recommendation ≥ {like:.0f}/5 (≥ {ev['min_overlap']} shared raters)",
                "Diversity: average genre dissimilarity (Jaccard distance) within a top-10 list",
            ], size=SMALL_SIZE + 1, width=6.0, gap=0.25),
            text("Baselines", BODY_SIZE, ACCENT, bold=True),
            bullets([
                "Single-vector embedding (Milestone 1)",
                "Genre overlap",
                "Popularity (most-rated films)",
                "Random, matched on rating count",
            ], size=SMALL_SIZE + 1, width=6.0, gap=0.18),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.3)
        cells = len(ev["sweep"]) + 1
        right = VGroup(
            text("Design", BODY_SIZE, ACCENT, bold=True),
            bullets([
                f"{ev['queries_evaluated']} query films from the {ev['movies']:,}-film catalog",
                f"Headline test: equal weights, top {ev['k']}",
                f"Sweep: top 5 / 10 / 20 × 16 weight settings ({cells} cells)",
                "Paired by query film: bootstrap 95% CIs, permutation p-values, Holm correction",
            ], size=SMALL_SIZE + 1, width=5.6, gap=0.25),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.3)
        note = panel(paragraph(
            "The proposal's blind viewer rating was not run. These are offline proxies, "
            "not a user study.", SMALL_SIZE, 5.2, FG), pad=0.25)
        right_col = VGroup(right, note).arrange(DOWN, aligned_edge=LEFT, buff=0.5)
        row = VGroup(left, right_col).arrange(RIGHT, buff=0.7, aligned_edge=UP)
        return place_top_left(row)


class QualityResultsSlide(DeckSlide):
    title = "Results: relevance and diversity"
    notes = """
    Christian. Dots are mean paired differences, bars are 95% CIs.
    Relevance: narrative is slightly below the single vector (−1.9 points,
    Holm p = 0.055) and not distinguishable from genre overlap. It beats a
    rating-matched random list and is far below popularity.
    Diversity: far more varied than genre matching (+54 points), but a bit
    less varied than the single vector.
    """

    def build(self):
        ev = evaluation()
        relevance = _forest("co_like_rate", "Relevance: co-like rate", (-30, 10), width=3.6)
        diversity = _forest("genre_diversity", "Diversity: genre spread", (-30, 60), width=3.6, show_labels=False)
        diversity.next_to(relevance, RIGHT, buff=0.6).align_to(relevance, UP)
        legend = VGroup(*[
            VGroup(Dot(radius=0.07, color=color), text(label, CAPTION_SIZE, MUTED)).arrange(RIGHT, buff=0.12)
            for color, label in [(GOOD, "narrative better"), (BAD, "narrative worse"),
                                 (UNSURE, "not significant (Holm p ≥ 0.05)")]
        ]).arrange(RIGHT, buff=0.5)
        context = caption(
            f"Equal weights, top {ev['k']}, {ev['queries_evaluated']} query films. "
            "Bars: 95% bootstrap CIs; colors use Holm-adjusted p-values."
        )
        charts = VGroup(relevance, diversity)
        return place_top_left(VGroup(charts, legend, context).arrange(DOWN, aligned_edge=LEFT, buff=0.45))


class TradeoffSlide(DeckSlide):
    title = "Weights trade relevance for diversity"
    notes = """
    Marcus. Each dot is one weight setting at top 10, measured against the
    single vector. No setting beats the single vector on relevance: 0 of 48
    cells. Plot-only stays closest. Characters-only and structure-only push
    diversity up by about 12 points but cost 5 to 8 points of relevance.
    So the sliders do work: they move the results along a trade-off.
    """

    def build(self):
        ev = evaluation()
        points = [("equal", ev["comparisons"]["single"])]
        points += [(row["profile"], row["versus"]["single"]) for row in ev["sweep"] if row["k"] == 10]
        x_range, y_range = (-12, 16), (-10, 2)
        width, height = 6.4, 4.5

        def at(x_pp: float, y_pp: float):
            return [(x_pp - x_range[0]) / (x_range[1] - x_range[0]) * width,
                    (y_pp - y_range[0]) / (y_range[1] - y_range[0]) * height, 0]

        frame = VGroup(
            Line(at(x_range[0], y_range[0]), at(x_range[1], y_range[0]), color=RULE),
            Line(at(x_range[0], y_range[0]), at(x_range[0], y_range[1]), color=RULE),
            DashedLine(at(0, y_range[0]), at(0, y_range[1]), color=MUTED, stroke_width=1.5, dash_length=0.06),
            DashedLine(at(x_range[0], 0), at(x_range[1], 0), color=MUTED, stroke_width=1.5, dash_length=0.06),
        )
        ticks = VGroup()
        for value in range(-10, 17, 5):
            ticks.add(text(f"{value:+d}" if value else "0", CAPTION_SIZE - 2, MUTED).next_to(at(value, y_range[0]), DOWN, buff=0.1))
        for value in range(-10, 3, 2):
            ticks.add(text(f"{value:+d}" if value else "0", CAPTION_SIZE - 2, MUTED).next_to(at(x_range[0], value), LEFT, buff=0.1))
        x_label = text("Diversity vs single vector (pp)", CAPTION_SIZE, MUTED).next_to(ticks, DOWN, buff=0.15)
        x_label.move_to([width / 2, x_label.get_y(), 0])
        y_label = text("Relevance vs single (pp)", CAPTION_SIZE, MUTED).rotate(1.5708)
        y_label.next_to(frame, LEFT, buff=0.75)

        names = {"equal": "Equal", "plot_only": "Plot only", "themes_only": "Themes only",
                 "characters_only": "Characters only", "tone_only": "Tone only",
                 "narrative_structure_only": "Structure only"}
        dots = VGroup()
        labels = VGroup()
        for profile, cell in points:
            x = cell["genre_diversity"]["mean_difference"] * 100
            y = cell["co_like_rate"]["mean_difference"] * 100
            named = profile in names
            dot = Dot(at(x, y), radius=0.085 if named else 0.06, color=ACCENT if named else OTHER)
            dots.add(dot)
            if named:
                label = text(names[profile], CAPTION_SIZE, FG)
                direction = {"equal": UP, "tone_only": DOWN}.get(profile, RIGHT)
                label.next_to(dot, direction, buff=0.12)
                labels.add(label)
        origin = VGroup(
            Dot(at(0, 0), radius=0.085, color=SECONDARY),
            text("Single vector", CAPTION_SIZE, SECONDARY).next_to(at(0, 0), UP + RIGHT, buff=0.08),
        )
        plot = VGroup(frame, ticks, x_label, y_label, dots, labels, origin)

        better = sum(1 for _, cell in points if cell["co_like_rate"]["mean_difference"] > 0)
        side = VGroup(
            text(f"{better} of {len(ev['sweep']) + 1}", 40, BAD, bold=True),
            paragraph("weight settings beat the single vector on relevance (all k)", SMALL_SIZE, 3.7, FG)
            if better == 0 else text("", SMALL_SIZE),
            bullets([
                "Plot only stays closest to the single vector",
                "Characters or structure alone: about +12 pp diversity for −5 to −8 pp relevance",
                "Grey: 10 random weightings",
            ], size=SMALL_SIZE, width=3.8, gap=0.25),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.3)
        row = VGroup(plot, side).arrange(RIGHT, buff=0.6, aligned_edge=UP)
        return place_top_left(row)


class CostSlide(DeckSlide):
    title = "Systems cost and the budget"
    notes = """
    Marshall. The narrative model costs about 2.4x the latency and 5x the
    vector memory, but in absolute terms it is tiny: well under 1 ms per query
    in process, about 11 ms over HTTP at 100 requests per second with zero errors.
    Budget we set: p95 under 100 ms and under 256 MiB of vectors. Passes on the
    real catalog. Memory, not latency, is what breaks first: about 29k films.
    The TMDB-scale points are synthetic vectors.
    """

    def build(self):
        bench = benchmark()
        latency = bench["latency_k10"]
        memory = bench["memory"]
        http = {(row["mode"], row["offered_rps"]): row for row in loadtest()["results"]}
        top_rate = max(rate for _, rate in http)
        single_http = http[("single", top_rate)]["latency"]["p95_ms"]
        multi_http = http[("multi", top_rate)]["latency"]["p95_ms"]
        errors = sum(row["errors"] for row in loadtest()["results"])
        ratio = latency["multi_equal_weights"]["p95_ms"] / latency["single"]["p95_ms"]
        rows = [
            ["", "Single", "Narrative"],
            ["p95 latency, in process", f"{latency['single']['p95_ms']:.2f} ms", f"{latency['multi_equal_weights']['p95_ms']:.2f} ms"],
            [f"p95 over HTTP, {top_rate:.0f} req/s", f"{single_http:.1f} ms", f"{multi_http:.1f} ms"],
            ["Vectors in memory", f"{memory['single_vectors_mb']:.1f} MiB", f"+{memory['narrative_vectors_mb']:.1f} MiB"],
            ["Compressed storage", "1×", f"{bench['storage']['narrative_to_single_ratio']:.1f}×"],
        ]
        cost_table = table(rows, [3.6, 1.6, 1.7], size=SMALL_SIZE, row_height=0.52, align=["l", "r", "r"],
                           colors={(0, 1): SECONDARY, (0, 2): ACCENT})
        facts = bullets([
            f"Narrative is {ratio:.1f}× slower, but still under 1 ms per query",
            f"{errors} errors across the load test (5–{top_rate:.0f} req/s)",
        ], size=SMALL_SIZE, width=6.6, gap=0.2)

        budget = bench["budget"]
        scale_rows = bench["scaling"]
        bar_w, max_h = 0.62, 2.9
        top_mb = max(row["vector_mb"] for row in scale_rows)
        limit = budget["memory_mb_limit"]
        bars = VGroup()
        for index, row in enumerate(scale_rows):
            h = row["vector_mb"] / top_mb * max_h
            over = row["vector_mb"] > limit
            color = BAD if over else (ACCENT if row["source"] == "subsample" else OTHER)
            bar = Rectangle(width=bar_w, height=h, fill_color=color, fill_opacity=1 if row["source"] == "subsample" else 0.55,
                            stroke_width=0).move_to([index * (bar_w + 0.25), h / 2, 0])
            films = row["movies"]
            label = text(f"{films / 1000:.0f}k" if films >= 10_000 else f"{films:,}", CAPTION_SIZE - 2, FG).next_to(bar, DOWN, buff=0.1)
            value = text(f"{row['vector_mb']:.0f}", CAPTION_SIZE - 2, MUTED).next_to(bar, UP, buff=0.06)
            bars.add(VGroup(bar, label, value))
        limit_y = limit / top_mb * max_h
        limit_line = DashedLine([-bar_w, limit_y, 0], [bars.get_right()[0] + 0.1, limit_y, 0], color=BAD, stroke_width=2, dash_length=0.08)
        limit_label = text(f"budget {limit:.0f} MiB", CAPTION_SIZE - 2, BAD).next_to(limit_line, UP, buff=0.06).align_to(limit_line, LEFT)
        chart_title = text("Vector memory (MiB) vs catalog size", SMALL_SIZE, FG, bold=True)
        chart_note = caption("Solid: real catalog subsets. Faded: synthetic vectors at larger sizes.", 5.0)
        chart = VGroup(bars, limit_line, limit_label)
        verdict = VGroup(
            text(f"Budget: p95 ≤ {budget['latency_p95_ms_limit']:.0f} ms, vectors ≤ {limit:.0f} MiB", CAPTION_SIZE + 1, FG),
            text("PASS on the real catalog" if budget["pass"] else "FAIL on the real catalog", SMALL_SIZE, GOOD if budget["pass"] else BAD, bold=True),
            text(f"Memory limit reached at ≈ {budget['largest_catalog_within_memory']:,} films", CAPTION_SIZE + 1, FG),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.12)
        right = VGroup(chart_title, chart, chart_note).arrange(DOWN, aligned_edge=LEFT, buff=0.3)
        left = VGroup(cost_table, facts, panel(verdict, pad=0.25)).arrange(DOWN, aligned_edge=LEFT, buff=0.45)
        row = VGroup(left, right).arrange(RIGHT, buff=0.8, aligned_edge=UP)
        return place_top_left(row)


class CasesSlide(DeckSlide):
    title = "Where it helps, and where it misses"
    notes = """
    Marcus. Shawshank: single matches prison and crime keywords; narrative
    finds escape-and-hope stories. Parasite: single matches Korean thrillers;
    narrative finds Shoplifters, another story about class and family.
    Pulp Fiction: narrative drifts to crime comedies like Analyze That; it
    matched "crime + comedy + ensemble" without the tone.
    """

    def build(self):
        picks = [
            ("The Shawshank Redemption", GOOD, "Helps",
             "Single matches prison keywords; narrative mostly finds escape and hope stories."),
            ("Parasite", GOOD, "Helps",
             "Single stays with Korean thrillers; narrative finds another story about class and family."),
            ("Pulp Fiction", BAD, "Misses",
             "Narrative drifts to light crime comedies: right ingredients, wrong tone."),
        ]
        by_title = {item["seed"]["title"]: item for item in samples()}
        columns = VGroup()
        col_w = 4.05
        for title_text, color, tag, reading in picks:
            item = by_title[title_text]
            year = item["seed"].get("year", "")
            head = VGroup(
                paragraph(f"{title_text} ({year})", SMALL_SIZE, col_w - 0.5, FG, bold=True),
                text(tag, CAPTION_SIZE, color, bold=True),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.1)
            lists = VGroup()
            for key, label, list_color in [("single", "Single vector", SECONDARY), ("multi", "Narrative", ACCENT)]:
                names = [film["title"] for film in item["recommendations"][key][:3]]
                lists.add(VGroup(
                    text(label, CAPTION_SIZE, list_color, bold=True),
                    paragraph("\n".join(names), CAPTION_SIZE + 1, col_w - 0.5, FG, line_spacing=0.8),
                ).arrange(DOWN, aligned_edge=LEFT, buff=0.12))
            lists.arrange(DOWN, aligned_edge=LEFT, buff=0.3)
            body = VGroup(head, lists, paragraph(reading, CAPTION_SIZE + 1, col_w - 0.5, MUTED)).arrange(DOWN, aligned_edge=LEFT, buff=0.35)
            columns.add(panel(body, pad=0.25))
        tallest = max(col.height for col in columns)
        for col in columns:
            box, content = col
            box.stretch_to_fit_width(col_w).stretch_to_fit_height(tallest)
            content.move_to(box.get_corner(UL) + [0.25, -0.25, 0], aligned_edge=UL)
        columns.arrange(RIGHT, buff=0.22, aligned_edge=UP)
        note = caption("Top recommendations from the full 6,194-film run (reports/output_samples.json).")
        return place_top_left(VGroup(columns, note).arrange(DOWN, aligned_edge=LEFT, buff=0.25))
