python scripts/13_regularize.py --name R0_baseline
python scripts/13_regularize.py --name R1_dropout0.3 --dropout 0.3
python scripts/13_regularize.py --name R2_tokdrop0.5  --tok-drop 0.5
python scripts/13_regularize.py --name R3_noise2px    --noise-px 2
python scripts/13_regularize.py --name R4_combo       --dropout 0.3 --tok-drop 0.5 --noise-px 2
