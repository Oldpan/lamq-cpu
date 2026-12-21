#!/bin/bash
set -euo pipefail
list="$(cd "$(dirname "$0")" && pwd)/vision.sha256"
root="${VISION:-/tmp/vision}"
mkdir -p "$root"
cd "$root"
url=https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-vision/resolve/36c564cb898919db32160ede13451944d0e1500b/2.5bpw
while read -r hash name;do
  if [ ! -e "$name" ] && [ "${1:-}" = --download ];then
    curl -fLSs --retry 4 "$url/$name" -o "$name.part"
    echo "$hash  $name.part" |sha256sum -c -
    mv -n "$name.part" "$name"
  fi
done <"$list"
sha256sum -c "$list"
