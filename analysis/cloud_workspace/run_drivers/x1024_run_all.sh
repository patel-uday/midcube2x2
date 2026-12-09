#!/bin/bash
cd ./analysis-workspace/cube2mid
M=./analysis-workspace/x1024/ckpt/xwide_best.pt; O=./analysis-workspace/x1024/out
DS=6,7,8,9,10,11 THREADS=2 python3 analysis_why8.py $M $O/why8_xwide.json 800 > $O/why8_xwide.log 2>&1
echo why8 done >> $O/progress.txt
MODE=A N=800 DS=2,3,4,5,6,7,8,9,10,11 THREADS=2 python3 analysis_checks63.py $M $O/A_frontier8_xwide_anypath_seed0.json > $O/A_xwide.log 2>&1
echo checks63 done >> $O/progress.txt
cd ./analysis-workspace/v11tests && python3 waypoint_score_model.py ./analysis-workspace/x1024/ckpt/xwide_best.pt ./analysis-workspace/x1024/ckpt/xwide_last.pt > $O/sample4242.log 2>&1; cp waypoint_model_eval.json $O/sample4242_xwide.json
echo sample4242 done >> $O/progress.txt
