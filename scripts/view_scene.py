"""
Minimal scene viewer — loads the MuJoCo XML and opens the interactive viewer.
Runs a passive physics loop so the object falls/settles under gravity.
Press Esc or close the window to quit.
"""

import time
import os
import mujoco
import mujoco.viewer

_HERE = os.path.dirname(os.path.abspath(__file__))
XML_PATH = os.path.join(_HERE, "..", "assets", "mujoco", "so100_pos_ctrl.xml")

model = mujoco.MjModel.from_xml_path(XML_PATH)
data = mujoco.MjData(model)

mujoco.mj_resetData(model, data)

with mujoco.viewer.launch_passive(model, data) as viewer:
    viewer.cam.lookat[:] = [0.2, 0.0, 0.1]
    viewer.cam.distance = 1.0
    viewer.cam.azimuth = 135
    viewer.cam.elevation = -20

    print("Viewer open — press Esc or close the window to quit.")
    while viewer.is_running():
        mujoco.mj_step(model, data)
        viewer.sync()
        time.sleep(model.opt.timestep)
