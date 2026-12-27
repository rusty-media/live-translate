#!/usr/bin/env bash
# Usage: scripts/bump-version.sh patch|minor|major|none
#
# Raises the version in VERSION (read by Gradle and the release workflow), the Cargo workspace (rust/Cargo.toml)
# and rust/Cargo.lock, then prints the new version. "none" changes nothing and prints the current one.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

kind="${1:-}"
old="$(tr -d '[:space:]' < VERSION)"
if [[ ! "$old" =~ ^([0-9]+)\.([0-9]+)\.([0-9]+)$ ]]; then
  echo "VERSION must be X.Y.Z, found '$old'" >&2
  exit 1
fi
major="${BASH_REMATCH[1]}" minor="${BASH_REMATCH[2]}" patch="${BASH_REMATCH[3]}"

case "$kind" in
  patch) patch=$((patch + 1)) ;;
  minor) minor=$((minor + 1)); patch=0 ;;
  major) major=$((major + 1)); minor=0; patch=0 ;;
  none) ;;
  *) echo "usage: $0 patch|minor|major|none" >&2; exit 2 ;;
esac
new="$major.$minor.$patch"

if [ "$new" != "$old" ]; then
  printf '%s\n' "$new" > VERSION
  python3 - "$old" "$new" <<'EOF'
import re, sys
old, new = sys.argv[1], sys.argv[2]

def edit(path, pattern, count):
    text = open(path).read()
    text, n = re.subn(pattern, lambda m: m.group(1) + f'"{new}"', text)
    if n != count:
        sys.exit(f"{path}: expected {count} version line(s) of {old}, found {n}")
    open(path, "w").write(text)

o = re.escape(old)
# The workspace version that every crate inherits (version.workspace = true).
edit("rust/Cargo.toml", rf'(\[workspace\.package\]\nversion = )"{o}"', 1)
# The lock file's entries of the workspace's own crates.
edit("rust/Cargo.lock", rf'(name = "voicetrans-[a-z]+"\nversion = )"{o}"', 3)
EOF
fi
echo "$new"
