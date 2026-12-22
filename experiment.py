import csv
from pathlib import Path
import numpy as np
import mujoco as mj
from duck_sim import Duck, DEFAULT_POSE, CTRL_DT, DECIMATION

LEVELS = [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.60, 0.70, 0.85, 1.00]
SEEDS = range(10)
NOISE = 0.02
SPEED = 0.30
N = 500

def trial(robot, k, correction, seed, record=False):
    robot.reset()
    robot.rng = np.random.default_rng(seed)
    robot.cmd[0] = SPEED
    d, m = robot.data, robot.model
    fall = None
    trace, poses = [], []
    for i in range(N):
        obs = robot.observation()[None]
        action = robot.sess.run(None, {robot.inp: obs})[0][0]
        robot.last_action = action.astype(float)
        target = DEFAULT_POSE + action
        q = d.qpos[robot.qadr]
        if correction and k != 1:
            target = q + (target - q) / k
        d.ctrl[:] = target
        mj.mj_step(m, d, nstep=DECIMATION)
        t = round((i+1)*CTRL_DT, 2)
        tilt = np.degrees(np.arccos(np.clip(-robot.gravity_in_body()[2], -1, 1)))
        if fall is None and robot.fallen():
            fall = t
        x,y,z = robot.pos()
        sat = np.mean(abs(d.actuator_force) >= m.actuator_forcerange[:,1]-1e-8)
        trace.append([t,x,y,z,tilt,sat])
        if record:
            poses.append(d.qpos.copy())
    ok = int(fall is None and x >= 0.30)
    row = [k,int(correction),seed,ok,fall,x,y,min(r[3] for r in trace),
           max(r[4] for r in trace),np.mean([r[5] for r in trace])]
    return row, trace, poses

def experiment():
    Path('data').mkdir(exist_ok=True)
    with open('data/runs.csv','w',newline='') as f, open('data/trace.csv','w',newline='') as g:
        runs, samples = csv.writer(f), csv.writer(g)
        runs.writerow('k corrected seed success fall_s x_m y_m min_z_m max_tilt_deg sat_fraction'.split())
        samples.writerow('k corrected seed t_s x_m y_m z_m tilt_deg sat_fraction'.split())
        for k in LEVELS:
            robot = Duck(motor_strength=k,obs_noise=NOISE)
            for mode in [False,True]:
                count = 0
                for seed in SEEDS:
                    row, trace, _ = trial(robot,k,mode,seed)
                    runs.writerow(row)
                    samples.writerows([row[:3]+r for r in trace])
                    count += row[3]
                print(k, int(mode), count, flush=True)
                f.flush()
if __name__ == '__main__':
    experiment()

