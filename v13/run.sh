#!/bin/bash
set -eu
cd "$(dirname "$0")"
mkdir -p results
for mode in off high xhigh;do
 mkdir -p "results/$mode"
 if [ ! -s "results/$mode/draft.json" ];then
  node draft.mjs "$mode" >"results/$mode/draft.log" 2>&1 || { tail -10 "results/$mode/draft.log";exit 1; }
 fi
 if [ ! -s "results/$mode/review.json" ];then
  node review.mjs "$mode" >"results/$mode/review.log" 2>&1 || { tail -12 "results/$mode/review.log";exit 1; }
 fi
 if [ -s "results/$mode/review.log" ]; then tail -1 "results/$mode/review.log"; fi
done
node page.mjs
