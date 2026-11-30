#!/usr/bin/env bash
# Render a still PNG of each slide into previews/ for layout checks.
# Usage: ./preview.sh [ClassName ...]   (default: every slide, in talk order)
# manim-slides raises an error after -s saves the frame; that error is expected and ignored.
set -uo pipefail
cd "$(dirname "$0")"
mkdir -p previews
mapfile -t ORDER < <(uv run python -c "import sys; sys.path.insert(0,'scenes'); from deck import ORDER; print('\n'.join(ORDER))" 2>/dev/null)
targets=("${@:-${ORDER[@]}}")
for name in "${targets[@]}"; do
  file=$(grep -l "^class ${name}(" scenes/s0*.py | head -1)
  [[ -z "$file" ]] && { echo "missing: $name"; continue; }
  uv run manim -s -qh "$file" "$name" >/dev/null 2>&1
  index=$(printf '%02d' $(( $(printf '%s\n' "${ORDER[@]}" | grep -nx "$name" | cut -d: -f1) )))
  png=$(ls -t media/images/$(basename "$file" .py)/${name}_ManimCE_*.png 2>/dev/null | head -1)
  if [[ -n "$png" ]]; then cp "$png" "previews/${index}-${name}.png"; echo "ok   ${index} ${name}"; else echo "FAIL ${name}"; fi
done
