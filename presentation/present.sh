#!/usr/bin/env bash
# Render the final deck and present it with manim-slides, or export it.
#   ./present.sh            render (1080p) and open the presenter (→ next, ← back, F fullscreen)
#   ./present.sh html       render and write final_deck.html (one offline file)
#   ./present.sh pdf        render and write final_deck.pdf (one page per slide)
set -euo pipefail
cd "$(dirname "$0")"
mapfile -t ORDER < <(uv run python -c "import sys; sys.path.insert(0,'scenes'); from deck import ORDER; print('\n'.join(ORDER))" 2>/dev/null)
for file in scenes/s0*.py; do
  classes=()
  for name in "${ORDER[@]}"; do grep -q "^class ${name}(" "$file" && classes+=("$name"); done
  [[ ${#classes[@]} -gt 0 ]] && uv run manim -qh "$file" "${classes[@]}" >/dev/null 2>&1
done
case "${1:-present}" in
  html) uv run manim-slides convert "${ORDER[@]}" final_deck.html --one-file --offline ;;
  pdf)  uv run manim-slides convert --to pdf "${ORDER[@]}" final_deck.pdf ;;
  *)    uv run manim-slides present "${ORDER[@]}" ;;
esac
