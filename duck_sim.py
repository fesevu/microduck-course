"""Microduck в MuJoCo на Python: обученная политика (ONNX) + «поломки».

Порт цикла управления из pollen-robotics/microduck-simulator (game.js),
который повторяет microduck_rl/scripts/infer_policy.py:
физика 200 Гц (dt = 0.005 с), политика 50 Гц (decimation 4).

Наблюдение 61D: [угловая скорость IMU (3), проекция гравитации (3),
углы суставов - стойка (14), скорости суставов (14), прошлое действие (14),
команда (13)]. Действие 14D: смещение уставки сервопривода от стойки.
"""
import os
from collections import deque

import mujoco
import numpy as np
import onnxruntime as ort

HERE = os.path.dirname(os.path.abspath(__file__))

JOINT_NAMES = [
    "left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
    "neck_pitch", "head_pitch", "head_yaw", "head_roll",
    "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle",
]
DEFAULT_POSE = np.array([
    0, -0.08726646259971647, -0.457924, -0.004940, 0.452984,
    0.3490658503988659, 0.3490658503988659, 0, 0,
    0, 0.08726646259971647, 0.457924, 0.004940, -0.452984,
])
TIMESTEP, DECIMATION = 0.005, 4
CTRL_DT = TIMESTEP * DECIMATION  # 0.02 с = 50 Гц


def build_model(xml_path=None):
    """MJCF утки + пол, свет и шахматная текстура для видео."""
    spec = mujoco.MjSpec.from_file(xml_path or os.path.join(HERE, "robot_allcollisions.xml"))
    spec.option.timestep = TIMESTEP
    spec.add_texture(name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D,
                     builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                     rgb1=[0.82, 0.85, 0.88], rgb2=[0.68, 0.72, 0.76],
                     width=512, height=512)
    mat = spec.add_material(name="grid", texrepeat=[10, 10], reflectance=0.05)
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid"
    spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE,
                            size=[0, 0, 0.05], material="grid")
    spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
                     builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                     rgb1=[0.93, 0.95, 0.98], rgb2=[0.75, 0.82, 0.9], width=256, height=256)
    spec.worldbody.add_light(pos=[0, 0, 2], dir=[0, 0, -1], diffuse=[0.8, 0.8, 0.8])
    spec.visual.global_.offwidth = 960
    spec.visual.global_.offheight = 540
    return spec.compile()


class Duck:
    """Утка + политика. Все «поломки» задаются параметрами конструктора."""

    def __init__(self, policy="BEST_alpha_walking.onnx", *,
                 friction=1.0,        # множитель трения пола и подошв
                 extra_mass=0.0,      # кг, груз на корпусе (сама утка ~0,74 кг в модели)
                 motor_strength=1.0,  # множитель kp и предела момента (просевшая батарея)
                 delay_steps=0,       # задержка команды в шагах политики (1 шаг = 20 мс)
                 obs_noise=0.0,       # СКО шума на угловой скорости и углах суставов
                 seed=0):
        self.model = build_model()
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.qadr = np.array([m.joint(n).qposadr[0] for n in JOINT_NAMES])
        self.dadr = np.array([m.joint(n).dofadr[0] for n in JOINT_NAMES])
        self.gyro_adr = m.sensor("imu_ang_vel").adr[0]
        self.trunk = m.body("trunk_base").id
        self.rng = np.random.default_rng(seed)

        # --- поломки ---
        m.geom_friction[:, 0] *= friction
        m.body_mass[self.trunk] += extra_mass
        m.actuator_gainprm[:, 0] *= motor_strength            # kp
        m.actuator_biasprm[:, 1] *= motor_strength            # -kp в смещении
        m.actuator_forcerange[:] *= motor_strength
        self.delay = deque(maxlen=delay_steps + 1)
        self.obs_noise = obs_noise

        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        path = policy if os.path.isabs(policy) else os.path.join(HERE, policy)
        self.sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name
        self.reset()

    def reset(self):
        d = self.data
        mujoco.mj_resetData(self.model, d)
        d.qpos[0:7] = [0, 0, 0.12, 1, 0, 0, 0]
        d.qpos[self.qadr] = DEFAULT_POSE
        d.ctrl[:] = DEFAULT_POSE
        mujoco.mj_forward(self.model, d)
        self.last_action = np.zeros(14)
        self.cmd = np.zeros(13)
        self.delay.clear()
        self.t = 0.0

    def gravity_in_body(self):
        R = self.data.xmat[self.trunk].reshape(3, 3)   # корпус -> мир
        return R.T @ np.array([0.0, 0.0, -1.0])

    def observation(self):
        d = self.data
        gyro = d.sensordata[self.gyro_adr:self.gyro_adr + 3].copy()
        q = d.qpos[self.qadr] - DEFAULT_POSE
        if self.obs_noise:
            gyro += self.rng.normal(0, self.obs_noise, 3)
            q += self.rng.normal(0, self.obs_noise, 14)
        return np.concatenate([gyro, self.gravity_in_body(), q,
                               d.qvel[self.dadr], self.last_action, self.cmd]).astype(np.float32)

    def step(self, vx=0.0, vy=0.0, wz=0.0):
        """Один шаг политики (20 мс): наблюдение -> сеть -> 4 шага физики."""
        self.cmd[0:3] = [vx, vy, wz]
        act = self.sess.run(None, {self.inp: self.observation()[None]})[0][0]
        self.last_action = act.astype(np.float64)
        self.delay.append(act)
        self.data.ctrl[:] = DEFAULT_POSE + self.delay[0]   # с задержкой, если она есть
        for _ in range(DECIMATION):
            mujoco.mj_step(self.model, self.data)
        self.t += CTRL_DT

    # ---------- удобные метрики ----------
    def fallen(self):
        return self.gravity_in_body()[2] > -0.5 or self.data.qpos[2] < 0.06

    def pos(self):
        return self.data.qpos[0:3].copy()


def run(duck, seconds=10.0, vx=0.2, vy=0.0, wz=0.0, push_at=None, push_force=(0, 0),
        push_time=0.1, render=False, camera_follow=True, fps=25):
    """Прогон: команда скорости на seconds секунд. Возвращает лог и кадры.

    push_at — время толчка (с), push_force — (Fx, Fy) в ньютонах.
    """
    n = int(seconds / CTRL_DT)
    log = {k: [] for k in ("t", "x", "y", "z", "vx", "tilt", "fallen")}
    frames = []
    renderer = None
    if render:
        renderer = mujoco.Renderer(duck.model, 540, 960)
        cam = mujoco.MjvCamera()
        cam.distance, cam.elevation, cam.azimuth = 0.9, -15, 120
    every = max(1, int(round(1 / (fps * CTRL_DT))))
    fell_at = None
    for k in range(n):
        t = k * CTRL_DT
        f = np.zeros(6)
        if push_at is not None and push_at <= t < push_at + push_time:
            f[0:2] = push_force
        duck.data.xfrc_applied[duck.trunk] = f
        duck.step(vx, vy, wz)
        p = duck.pos()
        g = duck.gravity_in_body()
        fl = duck.fallen()
        if fl and fell_at is None:
            fell_at = t
        log["t"].append(t); log["x"].append(p[0]); log["y"].append(p[1]); log["z"].append(p[2])
        log["vx"].append(duck.data.qvel[0])
        log["tilt"].append(np.degrees(np.arccos(np.clip(-g[2], -1, 1))))
        log["fallen"].append(fl)
        if renderer is not None and k % every == 0:
            if camera_follow:
                cam.lookat[:] = [p[0], p[1], 0.08]
            renderer.update_scene(duck.data, cam)
            frames.append(renderer.render())
    log = {k: np.array(v) for k, v in log.items()}
    log["fell_at"] = fell_at
    if renderer is not None:
        renderer.close()
    return log, frames


def summary(log, vx_cmd):
    """Метрики прогона: прошёл ли, упал ли, как точно держал скорость."""
    t, x = log["t"], log["x"]
    ok = ~log["fallen"]
    steady = (t > 2.0) & ok
    v_mean = np.mean(log["vx"][steady]) if steady.any() else float("nan")
    return {
        "упала_на_с": None if log["fell_at"] is None else round(float(log["fell_at"]), 2),
        "пройдено_м": round(float(x[ok][-1] - x[0]) if ok.any() else 0.0, 3),
        "средняя_vx": round(float(v_mean), 3),
        "ошибка_скорости_%": round(abs(v_mean - vx_cmd) / vx_cmd * 100, 1) if vx_cmd else None,
        "макс_наклон_град": round(float(np.max(log["tilt"][ok])) if ok.any() else 90.0, 1),
        "увод_вбок_м": round(float(abs(log["y"][ok][-1])) if ok.any() else float("nan"), 3),
    }