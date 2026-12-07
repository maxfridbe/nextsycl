#!/bin/bash
# the reference's conversion of each pair (pairs.py) into dump-<pair>/ (the CPU container, 12 GB): ref-pairs.sh WORK PLAN
W=${1:-/var/mnt/4TBSSD/cosyvc-work}
PLAN=${2:-/var/mnt/4TBSSD/fireredtts3-work/refs/plan.json}
M=/var/mnt/4TBSSD/nextsycl-models/cosyvoice3
python3 $W/cosyvoice3/pairs.py $PLAN | sed 's#/var/mnt/4TBSSD/fireredtts3-work/refs#/refs#g' | while read name src prm held; do
  $W/py.sh 12g $W/cosyvoice3/ref.py --model $M --yaml $W/cosyvoice3-min.yaml --code $W/src --source $src --prompt $prm --out $W/dump-$name > $W/dump-$name.log 2>&1
  echo "$name rc=$?"
done
echo PAIRS_DONE
