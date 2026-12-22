"""Reload a generated room exactly as it was labelled, plus small geometry helpers."""
import json

import mujoco
import numpy as np

from force_data.physics import portable_xml


def load_room(path):
    z = np.load(path)
    model = mujoco.MjModel.from_xml_string(portable_xml(str(z["xml"])))
    d0 = mujoco.MjData(model)
    d0.qpos[:] = z["qpos"]
    mujoco.mj_forward(model, d0)
    spec = json.loads(str(z["spec_json"]))
    return z, model, d0, spec


def tilt(R0, R):
    """Angle (deg) between the body's up axis before and after (rotation about a horizontal axis)."""
    return float(np.degrees(np.arccos(np.clip((R0 @ np.array([0, 0, 1.0])) @ (R @ np.array([0, 0, 1.0])), -1, 1))))


def look_at_quat(pos, target):
    fwd = (target - pos) / np.linalg.norm(target - pos)
    x = np.cross(fwd, [0, 0, 1.0]); x /= np.linalg.norm(x)
    z = -fwd
    y = np.cross(z, x)
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.stack([x, y, z], 1).flatten())
    return q
