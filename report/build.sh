#!/usr/bin/env bash
# Regenerate figure inputs from reports/*.json, then build main.pdf.
set -euo pipefail
cd "$(dirname "$0")"
python3 figures/make_figures.py
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
cp main.pdf ../final_report.pdf
