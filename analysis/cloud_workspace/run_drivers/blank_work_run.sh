#!/bin/bash
cd ./analysis-workspace/blank/work
M=./checkpoint-downloads/frontier8_anypath_blank_seed0_best.pt
O=./analysis-workspace/blank
DS=5,6,7,8 python3 runwith.py blank analysis_why8.py $M $O/why8_blank.json 800 > $O/why8_blank.log 2>&1
MODE=A N=800 DS=2,3,4,5,6,7,8,9 python3 runwith.py blank analysis_checks63.py $M ./analysis-workspace/checks63/A_frontier8_anypath_blank_seed0.json > ./analysis-workspace/checks63/A_frontier8_anypath_blank_seed0.log 2>&1
python3 runwith.py blank analyze_checkpoint.py --ckpt $M --out $O/probe --what probe > $O/probe.log 2>&1
echo DONE > $O/done.txt
