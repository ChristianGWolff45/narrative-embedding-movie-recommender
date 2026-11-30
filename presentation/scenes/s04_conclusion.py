"""Section 4: hypothesis scorecard, why it fell short, next steps, closing.

Render:  uv run manim -qh scenes/s04_conclusion.py ScorecardSlide LimitationsSlide NextStepsSlide ClosingSlide
"""
from manim import DOWN, LEFT, RIGHT, UP, UL, Line, VGroup

from deck import (
    CONTENT_WIDTH, LEFT_X, DeckSlide, benchmark, bullets, caption, evaluation, panel,
    paragraph, place_top_left, table, text,
)
from style import (
    ACCENT, BAD, BODY_SIZE, CAPTION_SIZE, FG, GOOD, MUTED, SMALL_SIZE, SUBTITLE_SIZE, UNSURE,
)


def _p(value: float) -> str:
    return "p < 0.001" if value < 0.001 else f"p = {value:.3f}".rstrip("0").rstrip(".")


class ScorecardSlide(DeckSlide):
    title = "Did we answer the question?"
    notes = """
    All three, or Christian. Go row by row against the hypothesis from slide 2.
    Relevance: not supported against the single vector, inconclusive against genre.
    Diversity: strongly better than genre matching, slightly worse than single.
    Preference match: not tested without the user study.
    Cost: higher, as predicted, but small and inside the budget at our scale.
    Bottom line: partly answered.
    """

    def build(self):
        ev = evaluation()
        comp = ev["comparisons"]
        bench = benchmark()
        sweep_cells = len(ev["sweep"]) + 1
        beat = sum(1 for row in ev["sweep"] if row["versus"]["single"]["co_like_rate"]["mean_difference"] > 0)
        beat += comp["single"]["co_like_rate"]["mean_difference"] > 0

        def cell(key, metric):
            c = comp[key][metric]
            return f"{c['mean_difference'] * 100:+.1f} pp, Holm {_p(c['p_value_holm'])}"

        latency_ratio = bench["latency_k10"]["multi_equal_weights"]["p95_ms"] / bench["latency_k10"]["single"]["p95_ms"]
        memory_ratio = bench["memory"]["narrative_vectors_mb"] / bench["memory"]["single_vectors_mb"]
        budget = bench["budget"]
        rows = [
            ["Hypothesis claim", "Verdict", "Evidence"],
            ["More relevant than single-embedding", "Not supported",
             f"{cell('single', 'co_like_rate')}; {beat} of {sweep_cells} settings better"],
            ["More relevant than genre-based", "Inconclusive", cell("genre", "co_like_rate")],
            ["More cross-genre diversity than genre-based", "Supported", cell("genre", "genre_diversity")],
            ["More diverse than single-embedding", "Not supported", cell("single", "genre_diversity")],
            ["Better match to viewer preferences", "Not tested", "Needs the blind rating; sliders do steer results"],
            ["Costs more latency and storage", "Supported",
             f"{latency_ratio:.1f}× latency, {memory_ratio:.0f}× vector memory"],
            ["Stays within a fixed budget", "Yes at 6k films",
             f"{budget['measured_multi_random_p95_ms']:.2f} ms, {budget['measured_total_vectors_mb']:.0f} MiB; "
             f"memory limit at ≈{budget['largest_catalog_within_memory'] // 1000}k films"],
        ]
        verdict_colors = {"Not supported": BAD, "Inconclusive": UNSURE, "Supported": GOOD,
                          "Not tested": UNSURE, "Yes at 6k films": GOOD}
        colors = {}
        for r, row in enumerate(rows[1:], start=1):
            colors[(r, 1)] = verdict_colors[row[1]]
            colors[("bold", r, 1)] = True
        score = table(rows, [5.3, 2.2, 5.5], size=CAPTION_SIZE + 2, row_height=0.5, colors=colors)
        bottom_line = panel(VGroup(
            text("Partly answered.", SMALL_SIZE + 2, FG, bold=True),
            paragraph(
                "The cost side held, and the cost is small. The relevance gain did not appear. "
                "Narrative embeddings bought control and cross-genre breadth, not accuracy.",
                SMALL_SIZE, CONTENT_WIDTH - 0.6, FG,
            ),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.15), pad=0.25)
        return place_top_left(VGroup(score, bottom_line).arrange(DOWN, aligned_edge=LEFT, buff=0.4))


class LimitationsSlide(DeckSlide):
    title = "Why it fell short, and what limits the result"
    notes = """
    Marcus. Our best explanation is label quality: the 3B model put character
    names where we asked for roles, and called Shawshank "nonlinear". The
    structure dimension was the weakest. The single document already contains
    the plot and cast, so separate vectors add little new signal.
    The metric itself favors popular films. And there was no user study, and
    the budget numbers were chosen after the proposal.
    """

    def build(self):
        methods = evaluation()["methods"]
        popular = methods["popular"]["co_like_rate_paired"]["mean"]
        single = methods["single"]["co_like_rate_paired"]["mean"]
        structure = next(row for row in evaluation()["sweep"]
                         if row["profile"] == "narrative_structure_only" and row["k"] == 10)
        structure_pp = structure["versus"]["single"]["co_like_rate"]["mean_difference"] * 100
        why = VGroup(
            text("Likely causes", BODY_SIZE, ACCENT, bold=True),
            bullets([
                "Label quality: the 3B model listed character names instead of roles, "
                "and labeled Shawshank's structure \"Nonlinear\"",
                f"Structure was the weakest dimension ({structure_pp:+.1f} pp vs single when used alone)",
                "The single document already includes plot and cast, so separate vectors add little new signal",
                f"The metric rewards popular films: popularity scores {popular:.2f} co-like vs {single:.2f} for single",
            ], size=SMALL_SIZE, width=6.0, gap=0.28),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.3)
        limits = VGroup(
            text("Limits of this study", BODY_SIZE, ACCENT, bold=True),
            bullets([
                "No user study: relevance is an offline proxy from ratings",
                "Budget numbers were set after the proposal, not before",
                "Results beyond 6,194 films use synthetic vectors",
                "Load test: one machine, short 5-second windows, up to 100 req/s",
            ], size=SMALL_SIZE, width=5.6, gap=0.28),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.3)
        return place_top_left(VGroup(why, limits).arrange(RIGHT, buff=0.7, aligned_edge=UP))


class NextStepsSlide(DeckSlide):
    title = "Next steps"
    notes = """
    Marcus. In order of expected payoff: better labels, learned default
    weights, and a hybrid with a popularity or collaborative signal. Then the
    scaling work, and the user study that would test the preference claim.
    """

    def build(self):
        groups = [
            ("Quality", [
                "Stronger labeler and a prompt that asks for roles, not names",
                "Learn default weights from the ratings data",
                "Blend in a popularity or collaborative-filtering signal",
            ]),
            ("Scale", [
                "float16 or reduced-dimension vectors: about 2× more films per MiB",
                "Approximate nearest-neighbor index for 100k+ films",
            ]),
            ("Evidence", [
                "Small blind user study to test the preference-match claim",
            ]),
        ]
        blocks = VGroup(*[
            VGroup(text(name, BODY_SIZE, ACCENT, bold=True),
                   bullets(items, size=SMALL_SIZE + 1, width=CONTENT_WIDTH - 0.5, gap=0.2)).arrange(DOWN, aligned_edge=LEFT, buff=0.22)
            for name, items in groups
        ]).arrange(DOWN, aligned_edge=LEFT, buff=0.45)
        return place_top_left(blocks)


class ClosingSlide(DeckSlide):
    show_footer = False
    notes = """
    All three. One-sentence recap, then questions.
    Backup: slides 10 to 12 for numbers; the evaluation report is in reports/.
    """

    def build(self):
        head = text("Thank you", 52, FG, bold=True)
        sub = text("Questions?", SUBTITLE_SIZE, MUTED)
        bar = Line([0, 0, 0], [1.2, 0, 0], color=ACCENT, stroke_width=8)
        recap = paragraph(
            "Splitting films into narrative dimensions gave viewers control and far more cross-genre "
            "variety than genre matching, at a small systems cost, but it did not make recommendations "
            "more relevant than a single embedding.",
            BODY_SIZE, 11.5, FG,
        )
        repo = text("github.com/ChristianGWolff45/narrative-embedding-movie-recommender", CAPTION_SIZE + 1, MUTED)
        team = text("Christian Wolff  ·  Marcus Sostak  ·  Marshall Pigford", SMALL_SIZE, FG)
        group = VGroup(head, sub, bar, recap, team, repo).arrange(DOWN, aligned_edge=LEFT, buff=0.35)
        bar.shift(DOWN * 0.1)
        recap.shift(DOWN * 0.2)
        team.shift(DOWN * 0.45)
        repo.shift(DOWN * 0.45)
        return group.move_to([LEFT_X, 2.6, 0], aligned_edge=UL)
