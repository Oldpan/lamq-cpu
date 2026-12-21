#!/usr/bin/env bash
# Use only the pinned LAMQ checkpoint. No Python or HF client required.
set -euo pipefail
cd "$(dirname "$0")/.."
WEIGHTS=${WEIGHTS:-weights}
HOT=${HOT:-/tmp/lamq-hot}
repo=shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-17.1GB
rev=80a08ecdc5c7cd0e95bac145ce3d8f6a14d69f04
mode=${1:---verify}
case "$mode" in
 --verify|--download) ;;
 *) echo "usage: bash v4/weights.sh [--verify|--download]" >&2; exit 2;;
esac
mkdir -p "$HOT" "$WEIGHTS"
verify_file(){
 local path=$1 size=$2 digest=$3 got
 [[ $(stat -c %s "$path") == "$size" ]] || return 1
 if [[ ${#digest} == 64 ]]; then
  got=$(sha256sum <"$path")
 else
  got=$( { printf 'blob %s\0' "$size"; cat "$path"; } | sha1sum)
 fi
 [[ ${got%% *} == "$digest" ]]
}
count=0
while IFS=$'\t' read -r digest size name; do
 [[ "$name" != */* && "$name" != .. && -n "$name" ]] || exit 2
 dir="$WEIGHTS"
 if [[ $name == *.safetensors && $name != embed* ]]; then dir="$HOT"; fi
 target="$dir/$name"
 if [[ ! -e "$target" ]]; then
  if [[ "$mode" != --download ]]; then echo "Missing $target" >&2; exit 1; fi
  echo "Fetching $name"
  curl -fSL --retry 4 -C - "https://huggingface.co/$repo/resolve/$rev/$name" -o "$target.partial"
  verify_file "$target.partial" "$size" "$digest" || { echo "Bad download $name" >&2; exit 1; }
  mv -n "$target.partial" "$target"
 else
  verify_file "$target" "$size" "$digest" || { echo "Unexpected contents $name" >&2; exit 1; }
 fi
 count=$((count+1))
done <v4/checksums.tsv
test "$count" = 140
echo "Verified $count checkpoint files."
