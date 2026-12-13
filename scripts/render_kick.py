"""Render three pictures of a kick: wind-up, impact, and the ball rolling to the target.

Run from the project folder (needs an OpenGL backend, e.g. MUJOCO_GL=egl on Linux):

    python -m scripts.render_kick

Writes results/figures/kick_1_windup.png, kick_2_impact.png, kick_3_rolling.png.
"""

from __future__ import annotations

from pathlib import Path

import mujoco
from PIL import Image

from kickball import Ball, Turf
from kickball.scene import build_xml
from kickball.sim import KICK_WINDUP, ROLL_TIMESTEP, Scene

FIGURES = Path("results/figures")
TARGET = 4.0  # m, a target marker on the pitch (for the picture only)
HIP_SPEED = 3.2  # rad/s

LOOK = """
  <visual><global offwidth="1600" offheight="1000"/><quality shadowsize="4096"/><headlight ambient="0.35 0.35 0.35" diffuse="0.55 0.55 0.55" specular="0.1 0.1 0.1"/></visual>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.86 0.91 0.96" rgb2="1 1 1" width="64" height="64"/>
    <texture name="grass" type="2d" builtin="checker" rgb1="0.30 0.58 0.30" rgb2="0.27 0.53 0.27" width="300" height="300"/>
    <material name="grass" texture="grass" texrepeat="12 12" reflectance="0"/>
  </asset>
"""


def scene_with_looks(ball: Ball, turf: Turf, target: float = TARGET) -> Scene:
    """The kick scene with a grass texture, a sky and a red target marker."""
    xml = build_xml(ball, turf)
    xml = xml.replace('<compiler angle="radian"/>', '<compiler angle="radian"/>' + LOOK)
    xml = xml.replace('size="0 0 0.5" rgba="0.25 0.55 0.3 1"/>',
                      'size="0 0 0.5" material="grass"/>\n'
                      f'    <geom name="target" type="cylinder" pos="{target} 0 0.001" size="0.25 0.001" '
                      'rgba="0.91 0.22 0.16 0.9"/>')
    return Scene(ball, turf, xml)


def snapshot(scene: Scene, renderer: mujoco.Renderer, camera: mujoco.MjvCamera, path: Path) -> None:
    renderer.update_scene(scene.data, camera)
    Image.fromarray(renderer.render()).save(path)


def main(width: int = 1600, height: int = 980, suffix: str = "", distance: float = 4.6) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    scene = scene_with_looks(Ball(), Turf(rolling=0.02))
    m, d = scene.model, scene.data
    renderer = mujoco.Renderer(m, height, width)
    camera = mujoco.MjvCamera()
    camera.lookat[:] = (1.75, 0.0, 0.40)
    camera.distance, camera.azimuth, camera.elevation = distance, 90.0, -14.0

    scene.settle()
    scene.set_leg(KICK_WINDUP)
    snapshot(scene, renderer, camera, FIGURES / f"kick_1_windup{suffix}.png")

    d.ctrl[scene.hip_ctrl] = HIP_SPEED
    while scene.foot_ball_force() == 0.0 and d.time < 3.0:
        mujoco.mj_step(m, d)
    mujoco.mj_step(m, d, nstep=6)  # a few steps into the impact
    snapshot(scene, renderer, camera, FIGURES / f"kick_2_impact{suffix}.png")

    mujoco.mj_step(m, d, nstep=120)
    scene.lock_leg()
    m.opt.timestep = ROLL_TIMESTEP
    scene.step(0.9)
    snapshot(scene, renderer, camera, FIGURES / f"kick_3_rolling{suffix}.png")
    print("ball at", round(scene.ball_x(), 2), "m")


if __name__ == "__main__":
    main()  # one large picture per moment
    main(1480, 600, "_wide", distance=2.7)  # wide strips for a three-picture slide
