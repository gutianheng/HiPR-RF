#!/usr/bin/env bash
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
mkdir -p "$root/third_party"
if [ ! -d "$root/third_party/Open-RFNet/.git" ]; then
  git clone https://github.com/chapter09/Open-RFNet "$root/third_party/Open-RFNet"
fi
git -C "$root/third_party/Open-RFNet" checkout 2520b8413626bbea1118e359b750a4784a58b507
