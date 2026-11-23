import genesis as gs
import cv2
import os
import torch
import numpy as np
gs.init(backend=gs.gpu)


scene = gs.Scene(show_viewer=False)
plane = scene.add_entity(gs.morphs.Plane())
franka = scene.add_entity(
    gs.morphs.MJCF(file='xml/franka_emika_panda/panda.xml'),
)
# add a camera 
cam = scene.add_camera(
    res    = (1280, 960),
    pos    = (3.5, 0.0, 2.5),
    lookat = (0, 0, 0.5),
    fov    = 30,
    GUI    = False
)

scene.build()

# render rgb, depth, segmentation mask and normal map
rgb, depth, segmentation, normal = cam.render(depth=True, segmentation=True, normal=True)
print(f"depth.shape: {depth.shape} | depth max-min: {depth.max()}, {depth.min()}")
# save the images
os.makedirs('logs/genesis', exist_ok=True)
cv2.imwrite('logs/genesis/rgb.png', rgb)
cv2.imwrite('logs/genesis/depth.png', depth)
cv2.imwrite('logs/genesis/segmentation.png', segmentation)
cv2.imwrite('logs/genesis/normal.png', normal)

# start camera recording. Genesis >=1.4 renders and encodes a frame on each scene.step() by itself
cam.start_recording(save_to_filename='logs/genesis/video.mp4', fps=60)

for i in range(120):
    scene.step()

    # change camera position
    cam.set_pose(
        pos    = (3.0 * np.sin(i / 60), 3.0 * np.cos(i / 60), 2.5),
        lookat = (0, 0, 0.5),
    )

# finalize the video file named in start_recording
cam.stop_recording()