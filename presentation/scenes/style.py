"""Shared visual language for every scene.

Import colors, fonts and sizes from here; never hardcode them in a scene.
Light theme: white background, dark text, one meaning per accent color.
"""
from manim import config

BG = "#FFFFFF"
config.background_color = BG

FG = "#1B1F24"         # body text
MUTED = "#6B7280"      # captions, footers, axes
RULE = "#D9DCE1"       # hairlines and table rules
PANEL = "#F4F5F7"      # light boxes behind grouped content

ACCENT = "#0F766E"     # teal: the narrative (multi-vector) system / the query
HIGHLIGHT = "#C2410C"  # orange: the recommended movie, the key number
SECONDARY = "#2563EB"  # blue: the single-vector baseline / the rest of the catalog
OTHER = "#9CA3AF"      # grey: other baselines

GOOD = "#15803D"       # verdict: supported
BAD = "#B91C1C"        # verdict: not supported
UNSURE = "#A16207"     # verdict: inconclusive / not tested

FONT = "DejaVu Sans"   # a system font every teammate has installed
TITLE_SIZE = 34
SUBTITLE_SIZE = 26
BODY_SIZE = 22
SMALL_SIZE = 17
CAPTION_SIZE = 14
