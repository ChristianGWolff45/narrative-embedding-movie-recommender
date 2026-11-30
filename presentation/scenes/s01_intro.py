"""Section 1: title, the question we asked, where Milestone 1 left off.

Render:  uv run manim -qh scenes/s01_intro.py TitleSlide QuestionSlide RecapSlide
"""
from manim import DOWN, LEFT, RIGHT, UP, UL, Line, RoundedRectangle, VGroup

from deck import (
    CONTENT_TOP, CONTENT_WIDTH, LEFT_X, DeckSlide, benchmark, bullets, caption, panel,
    paragraph, place_top_left, text,
)
from style import (
    ACCENT, BODY_SIZE, CAPTION_SIZE, FG, GOOD, MUTED, PANEL, RULE, SMALL_SIZE, SUBTITLE_SIZE,
)


class TitleSlide(DeckSlide):
    show_footer = False
    notes = """
    All three. Introduce the team and roles (same as the proposal).
    One sentence: we tested whether splitting a movie into narrative dimensions
    makes recommendations better, and what it costs.
    """

    def build(self):
        title = paragraph("What Makes Movies Similar?", 46, CONTENT_WIDTH, FG, bold=True)
        subtitle = paragraph(
            "Efficient Controllable Recommendations through Narrative Embeddings",
            SUBTITLE_SIZE, CONTENT_WIDTH, MUTED,
        )
        bar = Line(LEFT * 0, RIGHT * 1.2, color=ACCENT, stroke_width=8)
        kind = text("CSCE 585  ·  Final Presentation", SMALL_SIZE, ACCENT, bold=True)
        members = VGroup()
        for name, role in [
            ("Christian Wolff", "Evaluation / Interface Lead"),
            ("Marcus Sostak", "ML / Modeling Lead"),
            ("Marshall Pigford", "Data Integration / Pipeline Lead"),
        ]:
            name_text = text(name, BODY_SIZE, FG, bold=True)
            role_text = text(role, SMALL_SIZE, MUTED)
            # Fixed offset from the name's top, so descenders don't shift the role line.
            role_text.move_to(name_text.get_corner(UL) + DOWN * 0.48, aligned_edge=UL)
            members.add(VGroup(name_text, role_text))
        for index, member in enumerate(members):
            member.move_to([index * 4.3, 0, 0], aligned_edge=UL)
        head = VGroup(kind, title, subtitle).arrange(DOWN, aligned_edge=LEFT, buff=0.3)
        bar.next_to(head, DOWN, buff=0.45, aligned_edge=LEFT)
        members.next_to(bar, DOWN, buff=0.9, aligned_edge=LEFT)
        return VGroup(head, bar, members).move_to([LEFT_X, 2.2, 0], aligned_edge=UL)


class QuestionSlide(DeckSlide):
    title = "The question we asked"
    notes = """
    Christian. Read the research question exactly as it was in the proposal.
    Then the hypothesis: better cross-genre diversity and preference match,
    at the price of more storage and latency.
    "We'll grade ourselves against this at the end."
    """

    def build(self):
        label_q = VGroup(
            text("RESEARCH QUESTION", SMALL_SIZE, ACCENT, bold=True),
            text("as stated in our Project Idea presentation", CAPTION_SIZE, MUTED),
        ).arrange(RIGHT, buff=0.3, aligned_edge=DOWN)
        question = paragraph(
            "Can a multi-embedding movie recommender generate more relevant and diverse "
            "recommendations than single-embedding and genre-based baselines while meeting "
            "a fixed latency and storage budget?",
            26, CONTENT_WIDTH - 0.8, FG,
        )
        q_block = panel(VGroup(label_q, question).arrange(DOWN, aligned_edge=LEFT, buff=0.25), pad=0.4)

        label_h = text("HYPOTHESIS", SMALL_SIZE, ACCENT, bold=True)
        hypothesis = paragraph(
            "Our system will improve cross-genre diversity and how well recommendations match "
            "a user's similarity preferences, but will cost more storage and increased latency.",
            BODY_SIZE, CONTENT_WIDTH - 0.8, FG,
        )
        h_block = VGroup(label_h, hypothesis).arrange(DOWN, aligned_edge=LEFT, buff=0.25)
        group = VGroup(q_block, h_block).arrange(DOWN, aligned_edge=LEFT, buff=0.55)
        h_block.shift(RIGHT * 0.4)
        return place_top_left(group)


class RecapSlide(DeckSlide):
    title = "Where Milestone 1 left off"
    notes = """
    Marcus. At Milestone 1 we had stages 1 and 2: the single-embedding baseline
    (0.14 ms per title query) and a first five-vector prototype.
    Stages 3 and 4 were the plan; both are done now. The rest of the talk is
    what we built and what we found.
    """

    def build(self):
        stages = [
            ("1", "Single-embedding baseline", "Milestone 1", True),
            ("2", "Multi-embedding prototype", "Milestone 1", True),
            ("3", "Final multi-embedding testing", "Since Milestone 1", True),
            ("4", "Interface integration", "Since Milestone 1", True),
        ]
        card_width, pad = 3.05, 0.25
        contents = []
        for number, name, when, done in stages:
            head = VGroup(
                text(number, 26, ACCENT, bold=True),
                text("✓ Done" if done else "Planned", SMALL_SIZE, GOOD if done else MUTED, bold=True),
            ).arrange(RIGHT, buff=0.25)
            body = paragraph(name, 19, card_width - 2 * pad, FG, bold=True)
            sub = text(when, CAPTION_SIZE, MUTED)
            contents.append(VGroup(head, body, sub).arrange(DOWN, aligned_edge=LEFT, buff=0.2))
        card_height = max(c.height for c in contents) + 2 * pad
        cards = VGroup()
        for content in contents:
            box = RoundedRectangle(corner_radius=0.08, width=card_width, height=card_height,
                                   fill_color=PANEL, fill_opacity=1, stroke_width=0)
            content.move_to(box.get_corner(UL) + [pad, -pad, 0], aligned_edge=UL)
            cards.add(VGroup(box, content))
        cards.arrange(RIGHT, buff=0.18)

        baseline_ms = benchmark()["latency_k10"]["single"]["p95_ms"]
        points = bullets([
            "Milestone 1 baseline: all-MiniLM-L6-v2, 0.14 ms per title query",
            f"Now, on the real catalog: {baseline_ms:.2f} ms p95, consistent with Milestone 1",
            "Since then: real LLM labels for every film, a statistical evaluation harness, "
            "a cost benchmark and load test, and a web interface with weights and filters",
        ])
        group = VGroup(cards, points).arrange(DOWN, aligned_edge=LEFT, buff=0.6)
        return place_top_left(group)
