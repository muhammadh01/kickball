"""Animated GIFs for the README.

Run from the project folder (needs OpenGL, e.g. MUJOCO_GL=egl on Linux, and ffmpeg):

    python -m scripts.render_gif

Writes media/kick.gif (one kick to a target) and media/blind_vs_estimate.gif (the same
long-grass kick by the blind policy and by the policy that taps the ball first).
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from stable_baselines3 import PPO

from kickball import Ball, Turf, kick
from kickball.env import KickEnv, make_ball_turf
from kickball.estimator import Estimator
from kickball.sim import KICK_WINDUP, ROLL_TIMESTEP
from scripts.render_kick import scene_with_looks

MEDIA = Path("media")
FPS = 15
LONG_GRASS_CASE = 70106  # seed of a long-grass kick where the blind policy falls short


def load_font(size: int) -> ImageFont.ImageFont:
    for name in ("LiberationSans-Bold.ttf", "Arial Bold.ttf", "DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def kick_frames(ball: Ball, turf: Turf, target: float, hip_speed: float, width: int, height: int,
                camera: mujoco.MjvCamera, seconds: float) -> tuple[list[np.ndarray], float]:
    """Frames of one kick, filmed at FPS; also returns where the ball ended up."""
    scene = scene_with_looks(ball, turf, target)
    m, d = scene.model, scene.data
    renderer = mujoco.Renderer(m, height, width)
    scene.settle()
    start_x = scene.ball_x()
    scene.set_leg(KICK_WINDUP)
    d.ctrl[scene.hip_ctrl] = hip_speed

    frames, start, next_frame = [], d.time, 0.0
    touched, released_at, locked = False, None, False
    while d.time - start < seconds:
        if d.time - start >= next_frame:
            renderer.update_scene(d, camera)
            frames.append(renderer.render().copy())
            next_frame += 1.0 / FPS
        mujoco.mj_step(m, d)
        if locked:
            continue
        if scene.foot_ball_force() > 0.0:
            touched, released_at = True, None
        elif touched and released_at is None:
            released_at = d.time
        if released_at is not None and d.time - released_at > 0.03:
            scene.lock_leg()  # same as in a real kick: freeze the leg after the ball leaves
            m.opt.timestep = ROLL_TIMESTEP
            locked = True
    return frames, scene.ball_x() - start_x


def label(frame: np.ndarray, title: str, note: str = "") -> np.ndarray:
    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image)
    big, small = load_font(24), load_font(18)
    draw.rounded_rectangle((12, 10, 12 + max(draw.textlength(title, big), draw.textlength(note, small)) + 24,
                            46 if not note else 74), radius=8, fill=(255, 255, 255))
    draw.text((24, 16), title, font=big, fill=(20, 20, 20))
    if note:
        draw.text((24, 46), note, font=small, fill=(70, 70, 70))
    return np.asarray(image)


def save_gif(frames: list[np.ndarray], path: Path) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        for i, frame in enumerate(frames):
            Image.fromarray(frame).save(f"{tmp}/f{i:04d}.png")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", f"{tmp}/f%04d.png",
                        "-vf", "split[a][b];[a]palettegen=max_colors=128[p];[b][p]paletteuse=dither=bayer:bayer_scale=4",
                        "-loop", "0", str(path)], check=True)
    print(f"{path}: {len(frames)} frames, {path.stat().st_size / 1e6:.1f} MB")


def camera(lookat_x: float, distance: float) -> mujoco.MjvCamera:
    cam = mujoco.MjvCamera()
    cam.lookat[:] = (lookat_x, 0.0, 0.35)
    cam.distance, cam.azimuth, cam.elevation = distance, 90.0, -13.0
    return cam


def speed_for(ball: Ball, turf: Turf, target: float) -> float:
    """Hip speed that stops the ball at the target (bisection on the simulation)."""
    low, high = 1.5, 9.0
    for _ in range(20):
        mid = (low + high) / 2
        low, high = (mid, high) if kick(ball, turf, mid).distance < target else (low, mid)
    return (low + high) / 2


def one_kick() -> None:
    ball, turf, target = Ball(), Turf(rolling=0.02), 4.0
    frames, distance = kick_frames(ball, turf, target, speed_for(ball, turf, target), 640, 360,
                                   camera(1.9, 3.9), seconds=4.0)
    frames += [frames[-1]] * FPS  # hold the last picture for a second
    save_gif(frames, MEDIA / "kick.gif")


def blind_vs_estimate() -> None:
    estimator = Estimator.load("models/estimator.joblib")
    policies = {"blind": PPO.load("models/ppo_blind.zip", device="cpu"),
                "estimator": PPO.load("models/ppo_estimator.zip", device="cpu")}
    titles = {"blind": "Blind: kicks without knowing the grass",
              "estimator": "With estimate: taps first, then kicks"}
    rows = []
    for mode, policy in policies.items():
        env = KickEnv(mode, estimator if mode == "estimator" else None)
        obs, _ = env.reset(seed=LONG_GRASS_CASE)
        action, _ = policy.predict(obs, deterministic=True)
        *_, info = env.step(action)
        ball, turf = make_ball_turf(env.values)
        frames, distance = kick_frames(ball, turf, env.target, info["hip_speed"], 640, 300,
                                       camera(2.2, 4.4), seconds=3.2)
        miss = distance - env.target
        note = f"stopped {abs(miss):.2f} m {'short' if miss < 0 else 'past the target'}"
        frames = [label(f, titles[mode]) for f in frames] + [label(frames[-1], titles[mode], note)] * (2 * FPS)
        rows.append(frames)
    n = min(len(r) for r in rows)
    stacked = [np.vstack([rows[0][i], np.full((6, 640, 3), 255, np.uint8), rows[1][i]]) for i in range(n)]
    save_gif(stacked, MEDIA / "blind_vs_estimate.gif")


def main() -> None:
    MEDIA.mkdir(exist_ok=True)
    one_kick()
    blind_vs_estimate()


if __name__ == "__main__":
    main()
