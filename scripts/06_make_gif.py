"""Render the t_stop 3-way comparison as a GIF.

One failed episode, replayed three times with the only difference being when
(or whether) the brake is applied:

    no brake                  -> the cube falls
    brake at t_stop           -> the cube is saved
    brake at t_stop + lambda  -> the cube still falls

That contrast is the definition of t_stop, made visible: it is the last instant
an emergency stop still works, and one search step later it does not.

Output: results/t_stop_comparison.gif, sized for inline display in an email.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.backtracking import BRAKE_CLIP, BRAKE_GAIN, LAMBDA_SEC, _apply_params
from src.data_collection import IDLE_SEC
from src.env import SCENE_PATH, BoardEnv

PANEL_W, PANEL_H = 340, 260
LABEL_H = 44
FPS = 20                # frames captured per simulated second
FRAME_MS = 50           # play at capture speed; slowing it down read as sluggish
END_HOLD_MS = 1200      # sit on the outcome before looping
SETTLE_STEPS = 500      # matches BoardEnv.reset: 1 s for the cube to land
TAIL_SEC = 0.6          # keep rolling after the last event so the outcome lands
HOLD_SEC = 0.15         # linger just past the edge; any longer and the
                        # un-braked board outruns the frame
BOARD_HALF_X = 0.20     # board_top half-extent along the slide axis
COLORS = {"fall": (214, 69, 65), "save": (46, 139, 87)}

os.makedirs("results", exist_ok=True)


def _font(size):
    for path in ("/System/Library/Fonts/Supplemental/Arial Bold.ttf",
                 "/System/Library/Fonts/Helvetica.ttc"):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


TITLE_FONT = _font(21)


def _fixed_camera(model, span_x):
    """A camera bolted to the floor, framing [0, span_x] of board travel.

    This is how robot demos are normally shot, and it is the honest view: the
    board really does move and the cube really does lag behind it. A tracking
    camera inverts that, so a board racing across the room reads as a still
    board with a cube sliding on it under its own power. The cost is framing,
    which is what decides between the two cuts in MODES."""
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    width = span_x + 2 * BOARD_HALF_X + 0.3           # travel + board + margin
    fovy = np.deg2rad(model.vis.global_.fovy)
    visible_per_metre = 2 * np.tan(fovy / 2) * (PANEL_W / PANEL_H)
    cam.lookat = (span_x / 2, 0.0, 0.42)
    cam.distance = width / visible_per_metre
    # Steep enough that the horizon sits above the frame; at a shallower angle
    # the top fifth of every panel is empty black sky.
    cam.azimuth, cam.elevation = 90.0, -26.0
    return cam


def _staged_scene() -> str:
    """Write a render-only copy of the scene, so the trained-on file is untouched.

    The un-braked board runs well past the 6 m floor, and a plane's extent is
    baked in at compile time, so widening it in memory does nothing -- the last
    second renders as a black void. Neither change touches the dynamics we care
    about, which are over by t_fail."""
    with open(SCENE_PATH) as f:
        xml = f.read()
    xml = xml.replace('size="3 3 0.1"', 'size="60 60 0.1"')
    staged = os.path.join("results", "_render_scene.xml")
    with open(staged, "w") as f:
        f.write(xml)
    return staged


def _light_for_rendering(model):
    """A point light at the origin leaves the board behind; go directional."""
    model.light_type[0] = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
    model.light_pos[0] = (0.0, 0.0, 5.0)
    model.light_dir[0] = (0.2, 0.3, -1.0)


def roll(params, estop_time, duration, renderer, env, cam):
    """Replay the episode, braking at estop_time, capturing a frame per tick."""
    _apply_params(env, params)

    dt = env.model.opt.timestep
    every = max(1, round(1.0 / FPS / dt))
    force_mag, accel_sec = params["force_mag"], params["accel_sec"]
    frames = []

    # Film the settle instead of letting BoardEnv.reset() run it out of sight.
    # Every episode starts with the cube dropped 11.5 cm onto the board, and
    # showing that lands the setup without a word of caption.
    mujoco.mj_resetData(env.model, env.data)
    for step in range(SETTLE_STEPS):
        env.step(0.0)
        if step % every == 0:
            renderer.update_scene(env.data, camera=cam)
            frames.append(renderer.render().copy())

    off_t, fell = None, False
    for step in range(int(duration / dt)):
        t = step * dt
        if estop_time is None or t < estop_time:
            force = force_mag * min(max(t - IDLE_SEC, 0.0) / accel_sec, 1.0)
        else:
            vel = env.data.joint("board_x").qvel[0]
            force = float(np.clip(-BRAKE_GAIN * vel, -BRAKE_CLIP, BRAKE_CLIP))
        env.step(force)
        fell = fell or env.cube_fell()

        # Stop *filming* once the cube clears the board edge, not once
        # cube_fell() fires: by the time it is below 0.30 m the un-braked board
        # has carried the camera metres past it. Physics keeps running either
        # way, because cube_fell() is what decides the caption.
        overhang = abs(env.data.body("cube").xpos[0] - env.data.body("board").xpos[0])
        if off_t is None and overhang > BOARD_HALF_X:
            off_t = t
        if off_t is not None and t > off_t + HOLD_SEC:
            continue

        if step % every == 0:
            renderer.update_scene(env.data, camera=cam)
            frames.append(renderer.render().copy())
    return frames, fell


def label(frame, title, colour):
    """Stack a caption bar above one rendered frame.

    Title only. A second line of explanation was too small to read at panel
    width, and the panels say it better than the words did."""
    panel = Image.new("RGB", (PANEL_W, PANEL_H + LABEL_H), (255, 255, 255))
    panel.paste(Image.fromarray(frame), (0, LABEL_H))
    draw = ImageDraw.Draw(panel)
    draw.rectangle([0, 0, PANEL_W, LABEL_H], fill=colour)
    left, top, right, bottom = draw.textbbox((0, 0), title, font=TITLE_FONT)
    draw.text(((PANEL_W - (right - left)) // 2 - left,
               (LABEL_H - (bottom - top)) // 2 - top),
              title, fill=(255, 255, 255), font=TITLE_FONT)
    return panel


def _travel(params, estops, duration, env):
    """How far the board runs *while the camera is still filming*.

    Measuring the whole episode framed 3.19 m of an un-braked run that the GIF
    never shows -- filming stops shortly after the cube clears the edge. Using
    the same cutoff here keeps the frame tight and the cube large."""
    reach = 0.0
    dt = env.model.opt.timestep
    for estop in estops:
        _apply_params(env, params)
        env.reset()
        off_t = None
        for step in range(int(duration / dt)):
            t = step * dt
            if estop is None or t < estop:
                force = params["force_mag"] * min(
                    max(t - IDLE_SEC, 0.0) / params["accel_sec"], 1.0)
            else:
                vel = env.data.joint("board_x").qvel[0]
                force = float(np.clip(-BRAKE_GAIN * vel, -BRAKE_CLIP, BRAKE_CLIP))
            env.step(force)

            overhang = abs(env.data.body("cube").xpos[0]
                           - env.data.body("board").xpos[0])
            if off_t is None and overhang > BOARD_HALF_X:
                off_t = t
            if off_t is not None and t > off_t + HOLD_SEC:
                break
            reach = max(reach, abs(env.data.body("board").xpos[0]))
    return reach


# Two cuts of the same idea, both on a fixed camera.
#
# Braked runs stop within ~30 cm, so a tight frame holds them and the cube stays
# big. Including the un-braked run costs an order of magnitude -- it never stops,
# and on episode 41 it covers 3.65 m, shrinking the 5 cm cube to a few pixels.
# Episode 2639 pushes far more gently and only runs 1.66 m, so the three-panel
# cut uses that one.
MODES = [
    dict(name="2panel", episode=41, brakes=("t_stop", "t_stop+")),
    dict(name="3panel", episode=2639, brakes=("none", "t_stop", "t_stop+")),
]


def build(mode, data, t_stop_all) -> None:
    ep = mode["episode"]
    t_stop = float(t_stop_all[ep])
    t_fail = float(data["fail_time"][ep])
    params = {k: float(data[k][ep])
              for k in ("force_mag", "friction", "cube_mass", "accel_sec")}
    duration = t_fail + LAMBDA_SEC + TAIL_SEC

    # Titles carry no claim about which edge the cube leaves over, because that
    # is not fixed. Braking always pushes the cube forward relative to the
    # board, so where it ends up depends on how far back it had already slid --
    # which depends on the ramp. Episode 41 ramps slowly, the cube is barely
    # displaced at t_stop, and the brake throws it out over the leading edge;
    # episode 2639 ramps in a third of the time, the cube is already well back,
    # and the brake only just arrests it.
    spec = {
        "none": (None, "no brake"),
        "t_stop": (t_stop, f"brake at t_stop = {t_stop:.2f}s"),
        "t_stop+": (t_stop + LAMBDA_SEC, f"brake at t_stop + {LAMBDA_SEC:.2f}s"),
    }
    runs = [spec[k] for k in mode["brakes"]]

    env = BoardEnv(_staged_scene())
    _light_for_rendering(env.model)
    renderer = mujoco.Renderer(env.model, height=PANEL_H, width=PANEL_W)
    span = _travel(params, [r[0] for r in runs], duration, env)
    cam = _fixed_camera(env.model, span)

    print(f"\n[{mode['name']}] episode {ep}: t_fail={t_fail:.2f}s  "
          f"t_stop={t_stop:.2f}s  board travels up to {span:.2f}m")

    columns = []
    for estop, title in runs:
        frames, fell = roll(params, estop, duration, renderer, env, cam)
        colour = COLORS["fall"] if fell else COLORS["save"]
        columns.append([label(f, title, colour) for f in frames])
        print(f"  {title:34s} -> {'FELL' if fell else 'saved'}  ({len(frames)} frames)")

    # Panels that ended early freeze on their outcome so they stay in sync.
    cols = len(columns)
    n = max(len(c) for c in columns)
    strips = []
    for i in range(n):
        strip = Image.new("RGB", (PANEL_W * cols, PANEL_H + LABEL_H), (255, 255, 255))
        for col, frames in enumerate(columns):
            strip.paste(frames[min(i, len(frames) - 1)], (PANEL_W * col, 0))
        strips.append(strip.quantize(colors=128, method=Image.MEDIANCUT))

    # Per-frame durations, so the last frame can linger without duplicating it.
    durations = [FRAME_MS] * len(strips)
    durations[-1] = END_HOLD_MS

    out = f"results/t_stop_{mode['name']}.gif"
    strips[0].save(out, save_all=True, append_images=strips[1:],
                   duration=durations, loop=0, optimize=True)
    print(f"  saved {out}  ({n} frames, {sum(durations) / 1000:.1f}s playback, "
          f"{os.path.getsize(out) / 1e6:.2f} MB)")


def main() -> None:
    data = np.load("data/trajectories.npz", allow_pickle=True)
    t_stop_all = np.load("data/tstop.npz")["t_stop"]
    for mode in MODES:
        build(mode, data, t_stop_all)


if __name__ == "__main__":
    main()
