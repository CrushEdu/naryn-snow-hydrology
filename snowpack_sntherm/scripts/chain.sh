#!/bin/bash
cd /home/claude/grid
while pgrep -f z03_run.py >/dev/null; do sleep 10; done
CELLS=/home/claude/grid/cells_zones.csv TAG=zones_p100 python3 g04_collect.py > colz.log 2>&1
CELLS=/home/claude/grid/cells_zones.csv TAG=zones_p068 PF=0.68 python3 z03_run.py > run_z2.log 2>&1
CELLS=/home/claude/grid/cells_zones.csv TAG=zones_p068 python3 g04_collect.py >> colz.log 2>&1
TAG=grid_p055 PF=0.55 python3 g03_run.py > run_p055.log 2>&1; TAG=grid_p055 python3 g04_collect.py >> colz.log 2>&1
TAG=grid_p080 PF=0.80 python3 g03_run.py > run_p080.log 2>&1; TAG=grid_p080 python3 g04_collect.py >> colz.log 2>&1
echo CHAIN_DONE >> colz.log
