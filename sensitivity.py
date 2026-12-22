"""Физический коэффициент постоянен. Меняется только оценка в формуле."""
import csv
from experiment import Duck, trial, SEEDS, NOISE
robot=Duck(motor_strength=.35,obs_noise=NOISE)
with open('data/estimate.csv','w',newline='') as f:
    w=csv.writer(f)
    w.writerow('estimate corrected seed success fall_s x_m y_m min_z_m max_tilt_deg sat_fraction'.split())
    for estimate in [.15,.20,.25,.30,.35,.40,.45,.50,.60,.70,.85,1.0]:
        n=0
        for seed in SEEDS:
            row,_,_=trial(robot,estimate,True,seed)
            w.writerow(row)
            n+=row[3]
        print(estimate,n,flush=True)
