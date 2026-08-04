"""Smoke test (headless): verify MuJoCo physics and offscreen rendering.

Drops a cube onto a tray, saves snapshot frames to results/,
and prints the cube's final position. No GUI window needed.
"""
import mujoco
import matplotlib.pyplot as plt

SCENE_PATH = "assets/tray_scene.xml"
SNAPSHOT_TIMES = [0.0, 0.2, 0.5, 1.0, 2.0]   # seconds
SIM_DURATION = 2.0


def main() -> None:
    model = mujoco.MjModel.from_xml_path(SCENE_PATH)
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=480, width=640)

    snapshots = list(SNAPSHOT_TIMES)
    while data.time < SIM_DURATION:
        mujoco.mj_step(model, data)
        if snapshots and data.time >= snapshots[0]:
            renderer.update_scene(data)
            frame = renderer.render()
            path = f"results/smoke_t{snapshots[0]:.1f}s.png"
            plt.imsave(path, frame)
            print(f"saved {path}")
            snapshots.pop(0)

    cube_pos = data.body("cube").xpos
    print(f"cube final position: {cube_pos}")
    print("smoke test passed" if cube_pos[2] > 0.05 else "cube not on tray - check scene")


if __name__ == "__main__":
    main()