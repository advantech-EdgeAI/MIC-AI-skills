#!/usr/bin/env bash
# Install the skills in this repo for AI coding agents.
#
#   ./install.sh                          # symlink for Claude Code, Codex and Cursor
#   ./install.sh --targets claude,cursor  # selected agents only
#   ./install.sh --copy                   # copy instead of symlink
#   ./install.sh --force                  # back up and replace an existing skill of the same name
#
# Targets: claude -> ~/.claude/skills, codex -> ~/.codex/skills and ~/.agents/skills,
#          cursor -> ~/.cursor/skills
# Existing entries are never deleted: without --force they are skipped, with
# --force they are moved to <root>/../skills-backup/<name>.<timestamp>.
# Exit status 1 means at least one differing entry was skipped; up-to-date entries are fine.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TARGETS=claude,codex,cursor; MODE=symlink; FORCE=0
while [ $# -gt 0 ]; do
  case "$1" in
    --targets) [ $# -ge 2 ] || { echo "--targets needs a value" >&2; exit 2; }; TARGETS=$2; shift 2 ;;
    --targets=*) TARGETS=${1#*=}; shift ;;
    --copy) MODE=copy; shift ;;
    --force) FORCE=1; shift ;;
    -h|--help) sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

ROOTS=()
for t in ${TARGETS//,/ }; do
  case "$t" in
    claude) ROOTS+=("$HOME/.claude/skills") ;;
    codex)  ROOTS+=("$HOME/.codex/skills" "$HOME/.agents/skills") ;;
    cursor) ROOTS+=("$HOME/.cursor/skills") ;;
    *) echo "unknown target: $t (claude, codex, cursor)" >&2; exit 2 ;;
  esac
done

skipped=0
for root in "${ROOTS[@]}"; do
  mkdir -p "$root"; echo "[$root]"
  for src in "$REPO"/skills/*/; do
    src=${src%/}; name=$(basename "$src"); dst=$root/$name
    if [ "$MODE" = symlink ] && [ -L "$dst" ] && [ "$(readlink "$dst")" = "$src" ]; then
      echo "  = $name (already linked)"; continue
    fi
    if [ "$MODE" = copy ] && [ -d "$dst" ] && [ ! -L "$dst" ] && diff -rq "$src" "$dst" >/dev/null 2>&1; then
      echo "  = $name (already copied, identical)"; continue
    fi
    if [ -e "$dst" ] || [ -L "$dst" ]; then
      if [ "$FORCE" -eq 0 ]; then
        echo "  ! $name exists, skipped (use --force to back up and replace)"; skipped=1; continue
      fi
      bak="$(dirname "$root")/skills-backup/$name.$(date +%Y%m%d%H%M%S)"
      mkdir -p "$(dirname "$bak")"; mv "$dst" "$bak"; echo "  i $name backed up to $bak"
    fi
    if [ "$MODE" = symlink ]; then ln -s "$src" "$dst"; else cp -r "$src" "$dst"; fi
    echo "  + $name ($MODE)"
  done
done
echo "Done. Restart the agent session to pick up new skills."
exit $skipped
