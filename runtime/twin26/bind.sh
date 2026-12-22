#!/usr/bin/env bash
# Recreate only the interpreter links, never the base installation.
set -eo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
py=$(command -v python3.12)
for role in train sim; do
    v="$root/assets/python/$role"
    test -s "$v/pyvenv.cfg"
    mkdir -p "$v/bin"
    if [[ ! -e "$v/bin/python" ]]; then ln -s "$py" "$v/bin/python"; fi
    "$v/bin/python" -B -c 'import sys, pathlib; assert pathlib.Path(sys.prefix).resolve()==pathlib.Path(sys.argv[1]).resolve()' "$v"
done

# The sealed microphone worker resolves this name relative to its own file.
alias_path="$root/assets/tracks/a500_JMD70oT3"
if [[ ! -e "$alias_path" ]]; then ln -s A/acoustics "$alias_path"; fi
test "$(readlink "$alias_path")" = A/acoustics
