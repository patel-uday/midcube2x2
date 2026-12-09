#!/bin/bash
until [ -f ./analysis-workspace/n25/done.txt ]; do sleep 30; done
cd ./analysis-workspace/n25
U=./checkpoint-downloads
python3 scripts/strong_probe.py $U/runs_nov25/nodist/frontier8_anypath_nodist_seed0_best.pt sp_nodist.json > sp_nodist.log 2>&1
python3 scripts/strong_probe.py $U/frontier8_anypath_seed0_best.pt sp_anypath_s0.json > sp_anypath_s0.log 2>&1
python3 scripts/strong_probe.py $U/runs_nov25/nocurr/frontier8_anypath_nocurr_seed0_best.pt sp_nocurr.json > sp_nocurr.log 2>&1
echo DONE > done2.txt
