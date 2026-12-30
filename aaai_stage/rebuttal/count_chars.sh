#!/usr/bin/env bash
# Characters of each rebuttal response as it would be pasted into OpenReview (markdown, from LaTeX).
#   bash rebuttal/count_chars.sh [limit]      (default limit 1500)
LIMIT="${1:-1500}"; cd "$(dirname "$0")/../aaai/reviewers"
OUT="${TMPDIR:-/tmp}/rebuttal_md"; mkdir -p "$OUT"
for f in *.tex; do
  # blue \textcolor marks our tracked edits only; drop pandoc's <span> wrapper so it is not counted
  pandoc -f latex -t gfm --wrap=none "$f" | sed -E 's#<span style="color: blue">##g; s#</span>##g' > "$OUT/${f%.tex}.md"
  n=$(wc -m < "$OUT/${f%.tex}.md" | tr -d ' ')
  printf "%-16s %5d %s\n" "${f%.tex}" "$n" "$([ "$n" -le "$LIMIT" ] && echo ok || echo "OVER by $((n - LIMIT))")"
done
echo "markdown copies in $OUT"
