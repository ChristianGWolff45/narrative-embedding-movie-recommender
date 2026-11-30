"""Section 2: data pipeline, model, and the interface (with app screenshots).

Render:  uv run manim -qh scenes/s02_system.py PipelineSlide ModelSlide InterfaceSlide ExampleSlide ControlsSlide
"""
from manim import (
    DOWN, LEFT, RIGHT, UP, UL, Arrow, MathTex, RoundedRectangle, VGroup, Group,
)

from deck import (
    CONTENT_TOP, CONTENT_WIDTH, LEFT_X, RIGHT_X, DeckSlide, build_info, bullets, caption,
    evaluation, image, panel, paragraph, place_top_left, samples, table, text,
)
from style import (
    ACCENT, BODY_SIZE, CAPTION_SIZE, FG, MUTED, PANEL, SECONDARY, SMALL_SIZE,
)

DEMO_NOTE = "App screenshots: demo run on a 79-film sample of the real catalog and labels."


def _box(title: str, body: str, width: float, height: float, color: str = ACCENT) -> VGroup:
    head = text(title, 15, color, bold=True)
    detail = paragraph(body, CAPTION_SIZE, width - 0.4, FG)
    content = VGroup(head, detail).arrange(DOWN, aligned_edge=LEFT, buff=0.15)
    box = RoundedRectangle(corner_radius=0.08, width=width, height=height, fill_color=PANEL,
                           fill_opacity=1, stroke_width=0)
    content.move_to(box.get_corner(UL) + [0.2, -0.2, 0], aligned_edge=UL)
    return VGroup(box, content)


def _shawshank() -> dict:
    return next(item for item in samples() if item["seed"]["title"] == "The Shawshank Redemption")


class PipelineSlide(DeckSlide):
    title = "Data pipeline"
    notes = """
    Marshall. MovieLens gives ratings (used for evaluation); TMDB gives the
    synopsis, genres, keywords and cast. Films with at least 500 ratings and a
    TMDB match: 6,194. Qwen2.5-3B, run locally, labels each film with themes,
    tone, characters and story structure. Read the Shawshank label aloud.
    """

    def build(self):
        stages = [
            ("MovieLens 32M", "Ratings; keep films with ≥ 500 ratings"),
            ("TMDB API", "Synopsis, genres, keywords, director, cast"),
            ("Qwen2.5-3B", "LLM labels: themes, tone, characters, structure"),
            ("MiniLM encoder", "One 384-d vector per text field"),
            ("Weighted cosine", "Rank films by the viewer's weights"),
        ]
        width, height = 2.42, 1.6
        boxes = VGroup(*[_box(t, b, width, height) for t, b in stages]).arrange(RIGHT, buff=0.22)
        arrows = VGroup(*[
            Arrow(boxes[i].get_right(), boxes[i + 1].get_left(), buff=0.04, color=MUTED,
                  stroke_width=3, max_tip_length_to_length_ratio=0.5, tip_length=0.12)
            for i in range(len(boxes) - 1)
        ])
        flow = VGroup(boxes, arrows)

        label = _shawshank()["seed"]["label"]
        rows = [
            ["Themes", ", ".join(label["themes"][:6])],
            ["Tone", ", ".join(label["tone"])],
            ["Characters", ", ".join(label["characters"][:3]) + ", …"],
            ["Structure", ", ".join(label["narrative_structure"])],
        ]
        example_title = text("Example label  ·  The Shawshank Redemption (1994)", SMALL_SIZE, FG, bold=True)
        example = table(rows, [1.8, 6.4], size=CAPTION_SIZE + 1, row_height=0.46, header=False,
                        colors={(r, 0): MUTED for r in range(4)})
        example_block = VGroup(example_title, example).arrange(DOWN, aligned_edge=LEFT, buff=0.3)

        films = evaluation()["movies"]
        build = build_info()
        stats = VGroup(*[
            VGroup(text(value, 34, ACCENT, bold=True), text(name, CAPTION_SIZE, MUTED)).arrange(DOWN, aligned_edge=LEFT, buff=0.1)
            for value, name in [
                (f"{films:,}", "films with labels and ratings"),
                ("5", "narrative fields per film"),
                (f"{build['narrative_ms_per_film']:.1f} ms", "to encode one film's narrative vectors"),
            ]
        ]).arrange(DOWN, aligned_edge=LEFT, buff=0.35)

        lower = VGroup(example_block, stats).arrange(RIGHT, buff=0.7, aligned_edge=UP)
        group = VGroup(flow, lower).arrange(DOWN, aligned_edge=LEFT, buff=0.6)
        return place_top_left(group)


class ModelSlide(DeckSlide):
    title = "Model: five narrative vectors, one weighted score"
    notes = """
    Marcus. No model is trained from scratch (out of scope in the proposal).
    The baseline encodes one document per film. The narrative model encodes
    five fields separately. At query time the score is a weighted average of
    the five cosine similarities; the weights are the viewer's sliders.
    With several reference films we average their vectors first.
    """

    def build(self):
        formula_intro = text("Score of candidate film m for reference film q", SMALL_SIZE, MUTED)
        formula = MathTex(
            r"\mathrm{score}(q, m) \;=\; \frac{\sum_{d} w_d \,\cos\!\big(v_d(q),\, v_d(m)\big)}{\sum_{d} w_d}",
            color=FG, font_size=40,
        )
        dims = MathTex(
            r"d \in \{\text{plot},\ \text{themes},\ \text{characters},\ \text{tone},\ \text{structure}\},"
            r"\qquad w_d \in [0, 3]",
            color=MUTED, font_size=26,
        )
        formula_block = panel(VGroup(formula_intro, formula, dims).arrange(DOWN, buff=0.3), pad=0.35)

        rows = [
            ["", "Single-vector baseline", "Narrative model"],
            ["Text encoded", "One document: title, plot, genres, cast", "Five fields, each encoded separately"],
            ["Vectors per film", "1", "5 (+ the baseline vector)"],
            ["Encoder", "all-MiniLM-L6-v2, frozen", "all-MiniLM-L6-v2, frozen"],
            ["Viewer control", "None", "Five weights, genre and year filters"],
        ]
        comparison = table(rows, [3.0, 4.9, 4.9], size=SMALL_SIZE, row_height=0.48,
                           colors={(0, 1): SECONDARY, (0, 2): ACCENT})
        group = VGroup(formula_block, comparison).arrange(DOWN, aligned_edge=LEFT, buff=0.5)
        formula_block.match_x(comparison)
        return place_top_left(group)


class InterfaceSlide(DeckSlide):
    title = "The interface"
    notes = """
    Christian. Walk through the app: search or pick up to three films,
    choose Single or Narrative profile, move the sliders, apply filters.
    Results re-rank as the sliders move. Live demo next if time allows;
    otherwise use these screenshots.
    """

    def build(self):
        shot = image("screenshots/01-overview-top.png", 8.4)
        points = bullets([
            "Search, or pick up to three reference films",
            "Switch between the single and narrative profiles",
            "Five sliders, 0 to 3, re-rank results as they move",
            "Genre and year filters apply to both profiles",
            "Local web app: Python server, plain HTML/JS front end",
        ], size=19, width=4.0, gap=0.3)
        row = Group(shot, points).arrange(RIGHT, buff=0.45, aligned_edge=UP)
        note = caption(DEMO_NOTE)
        return place_top_left(Group(row, note).arrange(DOWN, aligned_edge=LEFT, buff=0.2))


class ExampleSlide(DeckSlide):
    title = "Example: The Shawshank Redemption"
    notes = """
    Marcus. The single vector matches surface features: prison and crime
    keywords (Felon, Get Hard, Starred Up). The narrative profile matches the
    story: escape, hope, endurance (The Great Escape, Grand Illusion,
    The Green Mile). This is the kind of difference we hoped for.
    """

    def build(self):
        sample = _shawshank()["recommendations"]
        columns = []
        for label, color, shot, key in [
            ("Single vector", SECONDARY, "screenshots/02-shawshank-single.png", "single"),
            ("Narrative, equal weights", ACCENT, "screenshots/03-shawshank-narrative.png", "multi"),
        ]:
            head = text(label, BODY_SIZE, color, bold=True)
            picture = image(shot, 6.3)
            titles = ", ".join(film["title"] for film in sample[key][:5])
            full = paragraph(f"Full-catalog top 5: {titles}", CAPTION_SIZE + 1, 6.3, FG)
            columns.append(Group(head, picture, full).arrange(DOWN, aligned_edge=LEFT, buff=0.22))
        row = Group(*columns).arrange(RIGHT, buff=0.4, aligned_edge=UP)
        note = caption(DEMO_NOTE + " Top-5 lists are from the full 6,194-film run.")
        return place_top_left(Group(row, note).arrange(DOWN, aligned_edge=LEFT, buff=0.3))


class ControlsSlide(DeckSlide):
    title = "Controllability: weights and filters"
    notes = """
    Christian. Same reference film. Themes up to 3, characters and structure
    off, comedies excluded, films up to 1999. Escape-and-hope stories rise to
    the top and the comedy drops out. The viewer decides what "similar" means.
    """

    def build(self):
        shot = image("screenshots/04-shawshank-themes-filtered.png", 8.4)
        settings_title = text("Settings in this view", SMALL_SIZE, MUTED, bold=True)
        settings = table(
            [["Themes", "3.0"], ["Plot, tone", "1.0"], ["Characters, structure", "0.0"],
             ["Exclude genre", "Comedy"], ["Years", "up to 1999"]],
            [2.9, 1.3], size=CAPTION_SIZE + 2, row_height=0.42, header=False, align=["l", "r"],
            colors={(r, 0): MUTED for r in range(5)},
        )
        effect_title = text("Effect", SMALL_SIZE, MUTED, bold=True)
        effect = paragraph(
            "Escape and hope stories rank first; the prison comedy drops out. "
            "The header reports how many films pass the filters.",
            CAPTION_SIZE + 2, 4.1, FG,
        )
        side = VGroup(settings_title, settings, effect_title, effect).arrange(DOWN, aligned_edge=LEFT, buff=0.25)
        effect_title.shift(DOWN * 0.2)
        effect.shift(DOWN * 0.2)
        row = Group(shot, side).arrange(RIGHT, buff=0.45, aligned_edge=UP)
        note = caption(DEMO_NOTE)
        return place_top_left(Group(row, note).arrange(DOWN, aligned_edge=LEFT, buff=0.2))
