"""Experiments in the kick scene: the light tap (probe), the kick, and physics checks."""

from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np

from .scene import BALL_RADIUS, TIMESTEP, Ball, Turf, build_xml

GRAVITY = 9.81
STOP_SPEED = 0.02  # m/s; below this the ball counts as stopped
ROLL_TIMESTEP = 0.002  # coarser steps once the foot has left the ball

KICK_WINDUP = -0.9  # rad, hip angle before a kick (leg swung back)
PROBE_WINDUP = -0.35  # rad, a short back-swing for the light tap
PROBE_SPEED = 0.8  # rad/s, hip speed of the light tap
KICK_SPEED_RANGE = (1.5, 9.0)  # rad/s, hip speeds the policy can choose from

PROBE_FEATURES = ["foot_speed", "launch_speed", "contact_time", "peak_force", "speed_025", "speed_050"]


@dataclass(frozen=True)
class Impact:
    foot_speed: float  # m/s, foot speed when it first touches the ball
    launch_speed: float  # m/s, top ball speed right after the impact
    contact_time: float  # s, how long foot and ball touched
    peak_force: float  # N, largest contact force between foot and ball


@dataclass(frozen=True)
class KickResult:
    impact: Impact
    distance: float  # m, where the ball stops, measured from where it lay
    time: float  # s, from the start of the swing until the ball stops


class Scene:
    """A compiled MuJoCo model plus its state, with names for the indices we use."""

    def __init__(self, ball: Ball, turf: Turf, xml: str | None = None):
        self.model = mujoco.MjModel.from_xml_string(xml or build_xml(ball, turf))
        self.data = mujoco.MjData(self.model)
        m = self.model
        ball_joint = m.joint("ball")
        self.ball_pos = int(ball_joint.qposadr[0])  # x, y, z, then a quaternion
        self.ball_vel = int(ball_joint.dofadr[0])  # vx, vy, vz, then wx, wy, wz
        self.leg_pos = {j: int(m.joint(j).qposadr[0]) for j in ("hip", "knee", "ankle")}
        self.leg_vel = {j: int(m.joint(j).dofadr[0]) for j in ("hip", "knee", "ankle")}
        self.hip_ctrl = int(m.actuator("hip").id)
        self.hip_lock = int(m.equality("hip_lock").id)
        self.ball_geom = int(m.geom("ball").id)
        self.foot_geom = int(m.geom("foot").id)
        self._force = np.zeros(6)
        self._vel = np.zeros(6)

    # --- state -------------------------------------------------------------
    def settle(self, seconds: float = 0.2) -> None:
        """Let the ball come to rest on the turf."""
        self.step(seconds)

    def set_leg(self, hip_angle: float) -> None:
        """Put the straight leg at `hip_angle` and hold it still."""
        d = self.data
        for j in ("hip", "knee", "ankle"):
            d.qpos[self.leg_pos[j]] = hip_angle if j == "hip" else 0.0
            d.qvel[self.leg_vel[j]] = 0.0
        d.ctrl[:] = 0.0
        d.eq_active[self.hip_lock] = 0
        mujoco.mj_forward(self.model, d)

    def lock_leg(self) -> None:
        """Freeze the hip where it is, so the foot cannot touch the ball again."""
        self.model.eq_data[self.hip_lock, 0] = self.data.qpos[self.leg_pos["hip"]]
        self.data.eq_active[self.hip_lock] = 1
        self.data.ctrl[self.hip_ctrl] = 0.0

    def step(self, seconds: float) -> None:
        n = max(1, round(seconds / self.model.opt.timestep))
        mujoco.mj_step(self.model, self.data, nstep=n)

    # --- measurements ------------------------------------------------------
    def ball_x(self) -> float:
        return float(self.data.qpos[self.ball_pos]) - 0.0

    def ball_height(self) -> float:
        return float(self.data.qpos[self.ball_pos + 2]) - BALL_RADIUS

    def ball_speed(self) -> float:
        """Horizontal speed of the ball."""
        v = self.data.qvel
        return math.hypot(v[self.ball_vel], v[self.ball_vel + 1])

    def foot_ball_force(self) -> float:
        """Normal force between foot and ball (0 when they do not touch)."""
        d, total = self.data, 0.0
        for i in range(d.ncon):
            pair = {d.contact[i].geom1, d.contact[i].geom2}
            if pair == {self.ball_geom, self.foot_geom}:
                mujoco.mj_contactForce(self.model, d, i, self._force)
                total += self._force[0]
        return total

    def foot_speed(self) -> float:
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_GEOM, self.foot_geom, self._vel, 0)
        return float(np.linalg.norm(self._vel[3:]))


def swing(scene: Scene, hip_speed: float, windup: float, max_time: float = 2.0) -> Impact:
    """Swing the leg from `windup` at `hip_speed` (rad/s) through the ball, then lock it.

    The hip is driven by a velocity servo; knee and ankle hold the leg straight.
    The swing ends 30 ms after the foot has left the ball (or after `max_time`).
    """
    m, d = scene.model, scene.data
    m.opt.timestep = TIMESTEP
    scene.set_leg(windup)
    d.ctrl[scene.hip_ctrl] = hip_speed
    start = d.time
    foot_speed = launch = contact_time = peak = 0.0
    touched, released_at = False, None

    while d.time - start < max_time:
        mujoco.mj_step(m, d)
        force = scene.foot_ball_force()
        if force > 0.0:
            if not touched:
                foot_speed = scene.foot_speed()
                touched = True
            contact_time += m.opt.timestep
            peak = max(peak, force)
            released_at = None
        elif touched and released_at is None:
            released_at = d.time
        if touched:
            launch = max(launch, scene.ball_speed())
        if released_at is not None and d.time - released_at > 0.03:
            break
    scene.lock_leg()
    return Impact(foot_speed, launch, contact_time, peak)


def roll_until_stop(scene: Scene, max_time: float = 30.0) -> float:
    """Keep simulating until the ball stops; return the time this took."""
    scene.model.opt.timestep = ROLL_TIMESTEP
    start = scene.data.time
    while scene.data.time - start < max_time and scene.ball_speed() >= STOP_SPEED:
        scene.step(0.02)
    return scene.data.time - start


def kick(ball: Ball, turf: Turf, hip_speed: float) -> KickResult:
    """One kick: swing the leg at `hip_speed` (rad/s) and wait until the ball stops."""
    scene = Scene(ball, turf)
    scene.settle()
    start_x, start_t = scene.ball_x(), scene.data.time
    impact = swing(scene, hip_speed, KICK_WINDUP)
    roll_until_stop(scene)
    return KickResult(impact, scene.ball_x() - start_x, scene.data.time - start_t)


def probe(ball: Ball, turf: Turf) -> dict[str, float]:
    """The light tap before the kick. Returns what a robot could measure.

    Foot speed and contact force come from the leg (joint encoders, a force sensor in
    the foot); the ball speeds come from tracking the ball with a camera.
    """
    scene = Scene(ball, turf)
    scene.settle()
    impact = swing(scene, PROBE_SPEED, PROBE_WINDUP)
    # swing() ends 30 ms after release; measure the ball 0.25 s and 0.5 s after release.
    scene.model.opt.timestep = ROLL_TIMESTEP
    scene.step(0.22)
    speed_025 = scene.ball_speed()
    scene.step(0.25)
    speed_050 = scene.ball_speed()
    return {
        "foot_speed": impact.foot_speed,
        "launch_speed": impact.launch_speed,
        "contact_time": impact.contact_time,
        "peak_force": impact.peak_force,
        "speed_025": speed_025,
        "speed_050": speed_050,
    }


def drop_test(pressure: float, drop_height: float = 2.0) -> float:
    """FIFA-style drop test: drop the ball from `drop_height`, return the rebound height."""
    scene = Scene(Ball(pressure=pressure), Turf())
    scene.set_leg(-1.2)
    scene.lock_leg()
    scene.data.qpos[scene.ball_pos + 2] = BALL_RADIUS + drop_height
    mujoco.mj_forward(scene.model, scene.data)

    bounced, top = False, 0.0
    while scene.data.time < 3.0:
        mujoco.mj_step(scene.model, scene.data)
        vz = scene.data.qvel[scene.ball_vel + 2]
        if not bounced and vz > 0:
            bounced = True
        if bounced:
            top = max(top, scene.ball_height())
            if vz < 0:  # past the top of the first bounce
                break
    return top


def roll_test(turf: Turf, speed: float = 3.0, seconds: float = 1.0) -> float:
    """Start the ball rolling without slipping; return its mean deceleration in m/s^2."""
    scene = Scene(Ball(), turf)
    scene.set_leg(-1.2)
    scene.lock_leg()
    scene.settle()
    scene.data.qvel[scene.ball_vel] = speed
    scene.data.qvel[scene.ball_vel + 4] = speed / BALL_RADIUS  # spin so the contact point does not slide
    scene.step(seconds)
    return (speed - scene.ball_speed()) / seconds


def expected_roll_deceleration(turf: Turf) -> float:
    """Theory for a rolling hollow ball: a = 0.6 * rolling * g / R."""
    # Torque from rolling resistance: rolling * m * g. With I = 2/3 m R^2 for a
    # thin shell and v = omega * R, this slows the ball by rolling * g * R / (R^2 + I/m).
    return turf.rolling * GRAVITY * BALL_RADIUS / (BALL_RADIUS**2 * (1 + 2 / 3))
