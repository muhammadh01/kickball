"""The kick scene: a size-5 football, a flat pitch and a robot leg that kicks.

All values are in SI units: metres, kilograms, seconds, radians.

Three properties change from one episode to the next:
  * ball mass      -> mass and inertia of the ball body
  * ball pressure  -> how long the ball stays squashed in an impact and how much
                      speed it gives back (contact stiffness and damping)
  * turf           -> sliding friction and rolling resistance of the ground

The leg hangs from a fixed hip and swings in the x-z plane. Hip, knee and ankle
are hinge joints. The ball lies at x = 0 and a kick sends it along +x.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

# Size-5 football (Laws of the Game): circumference 68-70 cm, mass 410-450 g.
BALL_RADIUS = 0.11
SIZE5_MASS = (0.41, 0.45)

# Training ranges for the other properties (first guess, see the sensitivity sweep).
PRESSURE_RANGE = (0.0, 1.0)  # 0 = soft, 1 = fully inflated
ROLLING_RANGE = (0.010, 0.040)  # m, short artificial turf ... long natural grass
SLIDING_RANGE = (0.4, 0.9)  # wet ... dry grass

# Leg: thigh and shank 0.42 m each, hip 1.0 m above the ground, 0.30 m behind the ball.
# With the leg straight down, the foot's toe sits right behind the ball at ball-centre
# height, so the foot meets the ball at the bottom of the swing.
HIP_HEIGHT = 1.00
HIP_X = -0.30
THIGH = 0.42
SHANK = 0.42
FOOT_RADIUS = 0.045
FOOT_HALF_LENGTH = 0.08
FOOT_OFFSET = (0.06, -0.05)  # foot centre relative to the ankle (x, z)
SEGMENT_MASS = {"thigh": 4.0, "shank": 2.5, "foot": 1.0}  # kg

# Hip drive: a velocity servo with limited torque. It is soft enough that the leg's
# own inertia does the hitting, like a real leg (effective mass of a few kg).
HIP_KV = 60.0
HIP_TORQUE = 200.0

# An impact lasts about 10 ms, so 0.5 ms steps give about 20 steps per impact.
TIMESTEP = 0.0005

# Ball pressure -> impact behaviour. Restitution 0.85 at full pressure matches the
# FIFA Quality Pro drop test: dropped from 2 m onto steel, the ball must rebound
# 1.35-1.55 m, and restitution = sqrt(rebound / drop height) = 0.82-0.88.
# The soft-ball values and both contact times are assumptions.
CONTACT_TIME = (0.014, 0.008)  # seconds, at pressure 0 and at pressure 1
RESTITUTION = (0.55, 0.85)  # at pressure 0 and at pressure 1


@dataclass(frozen=True)
class Ball:
    mass: float = 0.43  # kg
    pressure: float = 1.0  # 0 = soft, 1 = fully inflated


@dataclass(frozen=True)
class Turf:
    rolling: float = 0.016  # m; resisting torque = rolling * normal force
    sliding: float = 0.6  # sliding friction coefficient


def _lerp(low: float, high: float, t: float) -> float:
    return low + (high - low) * t


def impact_properties(pressure: float) -> tuple[float, float]:
    """Contact time (s) and restitution of a ball with this pressure."""
    p = min(max(pressure, 0.0), 1.0)
    return _lerp(*CONTACT_TIME, p), _lerp(*RESTITUTION, p)


def contact_solref(pressure: float) -> tuple[float, float]:
    """MuJoCo `solref` for the ball's contacts, as (-stiffness, -damping).

    MuJoCo treats a contact like a spring with a damper. For such a spring, the
    bounce (restitution e) and the contact time T fix the damping ratio zeta and
    the natural frequency omega:

        zeta  = -ln(e) / sqrt(pi^2 + ln(e)^2)
        omega = pi / (T * sqrt(1 - zeta^2))

    MuJoCo's direct form takes stiffness = omega^2 and damping = 2 * zeta * omega,
    written as negative numbers.
    """
    contact_time, restitution = impact_properties(pressure)
    log_e = math.log(restitution)
    zeta = -log_e / math.sqrt(math.pi**2 + log_e**2)
    omega = math.pi / (contact_time * math.sqrt(1.0 - zeta**2))
    return -(omega**2), -(2.0 * zeta * omega)


def build_xml(ball: Ball, turf: Turf) -> str:
    """MJCF model of the scene."""
    r = BALL_RADIUS
    inertia = 2.0 / 3.0 * ball.mass * r**2  # thin shell: a football is hollow
    stiffness, damping = contact_solref(ball.pressure)
    fx, fz = FOOT_OFFSET
    m = SEGMENT_MASS

    # Automatic collisions are off (contype/conaffinity = 0). The only contacts are
    # the two listed under <contact>, each with its own physics: condim 6 adds
    # rolling friction to ball-turf, and constant impedance (solimp) keeps the
    # stiffness and damping exactly as computed above. The hip lock (off at the
    # start) freezes the leg after the kick, so it cannot touch the ball twice.
    return f"""
<mujoco model="kickball">
  <compiler angle="radian"/>
  <option timestep="{TIMESTEP}" cone="elliptic"/>
  <default>
    <geom contype="0" conaffinity="0"/>
  </default>
  <worldbody>
    <light pos="0 -3 4" dir="0 0.6 -0.8"/>
    <geom name="turf" type="plane" size="0 0 0.5" rgba="0.25 0.55 0.3 1"/>
    <body name="ball" pos="0 0 {r}">
      <freejoint name="ball"/>
      <inertial pos="0 0 0" mass="{ball.mass}" diaginertia="{inertia} {inertia} {inertia}"/>
      <geom name="ball" type="sphere" size="{r}" rgba="0.95 0.95 0.95 1"/>
    </body>
    <body name="thigh" pos="{HIP_X} 0 {HIP_HEIGHT}">
      <joint name="hip" type="hinge" axis="0 -1 0" limited="true" range="-1.2 1.0"/>
      <geom name="thigh" type="capsule" fromto="0 0 0 0 0 {-THIGH}" size="0.06" mass="{m['thigh']}"/>
      <body name="shank" pos="0 0 {-THIGH}">
        <joint name="knee" type="hinge" axis="0 -1 0" limited="true" range="-2.0 0.0" damping="2"/>
        <geom name="shank" type="capsule" fromto="0 0 0 0 0 {-SHANK}" size="0.045" mass="{m['shank']}"/>
        <body name="foot" pos="0 0 {-SHANK}">
          <joint name="ankle" type="hinge" axis="0 -1 0" limited="true" range="-0.6 0.6" damping="1"/>
          <geom name="foot" type="capsule" size="{FOOT_RADIUS} {FOOT_HALF_LENGTH}"
                pos="{fx} 0 {fz}" euler="0 1.5707963 0" mass="{m['foot']}" rgba="0.15 0.15 0.15 1"/>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <velocity name="hip" joint="hip" kv="{HIP_KV}" forcelimited="true" forcerange="{-HIP_TORQUE} {HIP_TORQUE}"/>
    <position name="knee" joint="knee" kp="3000" forcelimited="true" forcerange="-400 400"/>
    <position name="ankle" joint="ankle" kp="1500" forcelimited="true" forcerange="-200 200"/>
  </actuator>
  <equality>
    <joint name="hip_lock" joint1="hip" polycoef="0 0 0 0 0" active="false"/>
  </equality>
  <contact>
    <pair geom1="ball" geom2="turf" condim="6"
          friction="{turf.sliding} {turf.sliding} 0.005 {turf.rolling} {turf.rolling}"
          solref="{stiffness} {damping}" solimp="0.99 0.99 0.001"/>
    <pair geom1="ball" geom2="foot" condim="3"
          friction="0.5 0.5 0.005 0.0001 0.0001"
          solref="{stiffness} {damping}" solimp="0.99 0.99 0.001"/>
  </contact>
</mujoco>
"""
