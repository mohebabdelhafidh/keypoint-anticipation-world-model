C="--steps 5000 --eval-every 1250 --seeds 0 1 2"
python scripts/17_policy.py --algo bc  $C --name BC_full
python scripts/17_policy.py --algo bc  $C --name BC_notarget  --no-target
python scripts/17_policy.py --algo bc  $C --name BC_noimage   --no-image
python scripts/17_policy.py --algo bc  $C --name BC_frozenenc --freeze-enc
python scripts/17_policy.py --algo iql $C --name IQL_full
python scripts/17_policy.py --algo iql $C --name IQL_noimage  --no-image
python scripts/17_policy.py --algo iql $C --name IQL_pigrad   --pi-grad
python scripts/17_policy.py --algo iql $C --name IQL_stagefeat --stage-feat
