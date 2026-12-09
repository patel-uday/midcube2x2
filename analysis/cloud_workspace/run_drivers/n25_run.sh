#!/bin/bash
cd ./analysis-workspace/cube2mid
U=./checkpoint-downloads/runs_nov25
O=./analysis-workspace/n25
for r in nodist nocurr; do
  M=$U/$r/frontier8_anypath_${r}_seed0_best.pt
  MODE=A N=800 DS=2,3,4,5,6,7,8,9 python3 analysis_checks63.py $M ./analysis-workspace/checks63/A_frontier8_anypath_${r}_seed0.json > ./analysis-workspace/checks63/A_frontier8_anypath_${r}_seed0.log 2>&1
  DS=5,6,7,8 python3 analysis_why8.py $M $O/why8_$r.json 800 > $O/why8_$r.log 2>&1
  python3 analyze_checkpoint.py --ckpt $M --out $O/probe_$r --what probe > $O/probe_$r.log 2>&1
done
echo DONE > $O/done.txt
