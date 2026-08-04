"""BoardEnv: a board carrying an object, driven along one axis.

Wraps the MuJoCo scene with a reset/step/observe interface so that
data collection, labeling, and evaluation all talk to one API.
"""
import mujoco
import numpy as np

SCENE_PATH = "assets/tray_scene.xml"


class BoardEnv:
    def __init__(self, scene_path: str = SCENE_PATH):
        self.model = mujoco.MjModel.from_xml_path(scene_path)
        self.data = mujoco.MjData(self.model)
        self.renderer = None  # created lazily, only if rendering is needed

    def reset(self) -> dict:
        """Reset the scene and let the cube settle onto the board."""
        mujoco.mj_resetData(self.model, self.data)
        for _ in range(500):  # settle phase (~1 sec)
            mujoco.mj_step(self.model, self.data)
        return self.get_observation()

    def step(self, force: float) -> dict:
        """Apply horizontal force to the board and advance one timestep."""
        self.data.ctrl[0] = force
        mujoco.mj_step(self.model, self.data)
        return self.get_observation()

    def get_observation(self) -> dict:
        board_pos = self.data.body("board").xpos.copy()
        cube_pos = self.data.body("cube").xpos.copy()
        return {
            "time": self.data.time,
            "board_pos": board_pos,
            "cube_pos": cube_pos,
            "rel_pos": cube_pos - board_pos,
            "cube_vel": self.data.body("cube").cvel.copy(),
            "contact_force": self._total_contact_force(),
        }

    def cube_fell(self) -> bool:
        """Failure check: cube dropped below the board surface."""
        return self.data.body("cube").xpos[2] < 0.30

    def _total_contact_force(self) -> float:
        """Sum of contact force magnitudes in the scene.

        Our proxy 'vibration' signal: slipping and impacts show up
        here before they are visible in relative position.
        """
        total = 0.0
        force = np.zeros(6)
        for i in range(self.data.ncon):
            mujoco.mj_contactForce(self.model, self.data, i, force)
            total += float(np.linalg.norm(force[:3]))
        return total

    def render_frame(self):
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.model, height=480, width=640)
        self.renderer.update_scene(self.data)
        return self.renderer.render()