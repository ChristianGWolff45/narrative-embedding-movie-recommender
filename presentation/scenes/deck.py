"""Layout helpers and data for the final deck.

Every slide subclasses DeckSlide: a static frame with a left-aligned title,
a content area, and a footer with the slide number. Animations can be added
later inside build() without touching the layout code.

All numbers come from the recommender's report files in ../../reports.
"""
from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path
import textwrap

from manim import (
    BOLD, DOWN, LEFT, ORIGIN, RIGHT, UL, UP, DL, UR, ImageMobject, Line, Mobject,
    Rectangle, RoundedRectangle, Text, VGroup, Group,
)
from manim_slides import Slide

from style import (
    ACCENT, BODY_SIZE, CAPTION_SIZE, FG, FONT, MUTED, PANEL, RULE, SMALL_SIZE, TITLE_SIZE,
)

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports"
ASSETS = Path(__file__).resolve().parents[1] / "assets"

# Content area in frame units (frame is 14.22 x 8).
LEFT_X = -6.5
RIGHT_X = 6.5
CONTENT_TOP = 2.35
CONTENT_BOTTOM = -3.25
CONTENT_WIDTH = RIGHT_X - LEFT_X

# Talk order. Slide numbers in the footer and present.sh both follow this list.
ORDER = [
    "TitleSlide", "QuestionSlide", "RecapSlide",
    "PipelineSlide", "ModelSlide", "InterfaceSlide", "ExampleSlide", "ControlsSlide",
    "EvaluationMethodSlide", "QualityResultsSlide", "TradeoffSlide", "CostSlide", "CasesSlide",
    "ScorecardSlide", "LimitationsSlide", "NextStepsSlide", "ClosingSlide",
]


# ---------------------------------------------------------------- data

@lru_cache
def report(name: str) -> dict:
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))


def evaluation() -> dict:
    return report("evaluation.json")


def benchmark() -> dict:
    return report("reconstruction_benchmark.json")


def loadtest() -> dict:
    return report("loadtest.json")


def build_info() -> dict:
    return report("movie_embeddings.build.json")


def samples() -> list[dict]:
    data = report("output_samples.json")
    return data if isinstance(data, list) else data["samples"]


def pp(value: float, signed: bool = True) -> str:
    """Fraction -> percentage points string."""
    return f"{value * 100:+.1f}" if signed else f"{value * 100:.1f}"


# ---------------------------------------------------------------- text

def text(content: str, size: float = BODY_SIZE, color: str = FG, bold: bool = False, **kwargs) -> Text:
    return Text(content, font=FONT, font_size=size, color=color, weight=BOLD if bold else "NORMAL", **kwargs)


@lru_cache(maxsize=4096)
def _width(content: str, size: float, bold: bool) -> float:
    return text(content, size, FG, bold).width if content.strip() else 0.0


def wrap(content: str, size: float, width: float, bold: bool = False) -> list[str]:
    """Greedy word wrap using measured glyph widths."""
    lines: list[str] = []
    for raw in content.split("\n"):
        current = ""
        for word in raw.split():
            trial = f"{current} {word}".strip()
            if current and _width(trial, size, bold) > width:
                lines.append(current)
                current = word
            else:
                current = trial
        lines.append(current)
    return lines


def paragraph(content: str, size: float = BODY_SIZE, width: float = CONTENT_WIDTH, color: str = FG,
              bold: bool = False, line_spacing: float = 0.9) -> Text:
    """One multi-line Text block, so the font controls baseline spacing."""
    return text("\n".join(wrap(content, size, width, bold)), size, color, bold, line_spacing=line_spacing)


def bullets(items, size: float = BODY_SIZE, width: float = CONTENT_WIDTH, gap: float = 0.32,
            color: str = FG) -> VGroup:
    """items: strings, or (level, string) tuples for sub-bullets."""
    rows = []
    for item in items:
        level, content = item if isinstance(item, tuple) else (0, item)
        item_size = size if level == 0 else size * 0.85
        indent = 0.45 * level
        marker = text("•" if level == 0 else "–", item_size, ACCENT if level == 0 else MUTED)
        body = paragraph(content, item_size, width - indent - 0.45, color if level == 0 else MUTED)
        marker.next_to(body, LEFT, buff=0.22).align_to(body, UP)
        rows.append(VGroup(marker, body))
    group = VGroup(*rows).arrange(DOWN, aligned_edge=LEFT, buff=gap)
    for row, item in zip(rows, items):
        level = item[0] if isinstance(item, tuple) else 0
        row.shift(RIGHT * 0.45 * level)
    return group


def place_top_left(mob: Mobject, x: float = LEFT_X, y: float = CONTENT_TOP) -> Mobject:
    return mob.move_to([x, y, 0], aligned_edge=UL)


# ---------------------------------------------------------------- blocks

def panel(content: Mobject, pad: float = 0.3, fill: str = PANEL, stroke: str | None = None) -> VGroup:
    box = RoundedRectangle(
        corner_radius=0.08, width=content.width + 2 * pad, height=content.height + 2 * pad,
        fill_color=fill, fill_opacity=1, stroke_color=stroke or fill, stroke_width=1.5 if stroke else 0,
    ).move_to(content)
    return VGroup(box, content)


def image(name: str, width: float) -> Group:
    picture = ImageMobject(str(ASSETS / name))
    picture.width = width
    frame = Rectangle(width=picture.width, height=picture.height, stroke_color=RULE, stroke_width=2).move_to(picture)
    return Group(picture, frame)


def caption(content: str, width: float = CONTENT_WIDTH) -> Text:
    return paragraph(content, CAPTION_SIZE, width, MUTED)


def table(rows: list[list], widths: list[float], size: float = SMALL_SIZE, row_height: float = 0.5,
          header: bool = True, align: list[str] | None = None, colors: dict | None = None) -> VGroup:
    """rows of strings; colors maps (row, col) -> color; align per column: 'l' or 'r'."""
    align = align or ["l"] * len(widths)
    colors = colors or {}
    total = sum(widths)
    group = VGroup()
    # Align cells by their tops (cap height), so descenders don't shift a row's baseline.
    half_cap = text("H", size, FG).height / 2
    y = 0.0
    for r, row in enumerate(rows):
        x = 0.0
        is_header = header and r == 0
        for c, cell in enumerate(row):
            color = colors.get((r, c), MUTED if is_header else FG)
            mob = text(str(cell), size * (0.9 if is_header else 1), color, bold=is_header or colors.get(("bold", r, c), False))
            top = y + half_cap
            if align[c] == "r":
                mob.move_to([x + widths[c] - 0.1, top, 0], aligned_edge=UR)
            else:
                mob.move_to([x + 0.1, top, 0], aligned_edge=UL)
            group.add(mob)
            x += widths[c]
        rule_y = y - row_height / 2 - 0.04
        group.add(Line([0, rule_y, 0], [total, rule_y, 0], color=FG if is_header else RULE,
                       stroke_width=2 if is_header else 1))
        y -= row_height
    return group


# ---------------------------------------------------------------- slide base

class DeckSlide(Slide):
    """A static slide: title, content from build(), footer. Override build()."""

    title = ""
    notes = ""
    show_footer = True

    def build(self) -> Mobject | None:
        return None

    def header(self) -> VGroup:
        heading = text(self.title, TITLE_SIZE, FG, bold=True)
        heading.move_to([LEFT_X, 3.45, 0], aligned_edge=UL)
        bar = Line([LEFT_X, 2.78, 0], [LEFT_X + 0.9, 2.78, 0], color=ACCENT, stroke_width=6)
        return VGroup(heading, bar)

    def footer(self) -> VGroup:
        number = ORDER.index(type(self).__name__) + 1
        left = text("CSCE 585  ·  Narrative Embedding Movie Recommender", CAPTION_SIZE - 2, MUTED)
        left.move_to([LEFT_X, -3.72, 0], aligned_edge=LEFT)
        right = text(f"{number}", CAPTION_SIZE - 2, MUTED)
        right.move_to([RIGHT_X, -3.72, 0], aligned_edge=RIGHT)
        return VGroup(left, right)

    def construct(self):
        parts = []
        if self.title:
            parts.append(self.header())
        content = self.build()
        if content is not None:
            parts.append(content)
        if self.show_footer:
            parts.append(self.footer())
        self.add(*parts)
        self.next_slide(notes=textwrap.dedent(self.notes).strip())
        self.wait(0.1)
