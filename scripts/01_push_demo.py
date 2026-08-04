"""Push demo: drive the board hard enough that the cube slides off.

Our first engineered failure. Saves frames to results/push_*.png
and prints when the cube falls.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib.pyplot as plt

from src.env import BoardEnv

PUSH_FORCE = 1.0        # constant horizontal force on the board
MAX_STEPS = 2000        # ~4 seconds of simulation
FRAME_EVERY = 50       # save a frame every N steps

os.makedirs("results", exist_ok=True)


def main() -> None:
    env = BoardEnv()
    env.reset()

    for step in range(MAX_STEPS):
        obs = env.step(PUSH_FORCE)
        if step % FRAME_EVERY == 0:
            plt.imsave(f"results/push_{step:04d}.png", env.render_frame())
        if env.cube_fell():
            print(f"cube fell at t={obs['time']:.2f}s (step {step})")
            print(f"final rel_pos: {obs['rel_pos']}")
            plt.imsave("results/push_fail_moment.png", env.render_frame())
            break
    else:
        print("cube survived - increase PUSH_FORCE or lower friction")


if __name__ == "__main__":
    main()