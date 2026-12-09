#!/bin/bash
cd ./analysis-workspace/cube2mid
M=./checkpoint-downloads/frontier12_anypath_seed0_best.pt
O=./analysis-workspace/f12
MODE=A N=800 DS=2,3,4,5,6,7,8,9 python3 analysis_checks63.py $M ./analysis-workspace/checks63/A_frontier12_anypath_seed0.json > ./analysis-workspace/checks63/A_frontier12_anypath_seed0.log 2>&1
DS=6,7,8,9 python3 analysis_why8.py $M $O/why8_frontier12.json 800 > $O/why8_frontier12.log 2>&1
python3 analyze_checkpoint.py --ckpt $M --out $O/probe --what probe > $O/probe.log 2>&1
MODE=B NB=300 SRC=5,6,7 PASSES=4,6 DT=3,4,8 python3 analysis_checks63.py $M ./analysis-workspace/checks63/B_frontier12_anypath_seed0.json > ./analysis-workspace/checks63/B_frontier12_anypath_seed0.log 2>&1
echo DONE > $O/done.txt
