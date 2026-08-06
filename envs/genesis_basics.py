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

# start camera recording. Once this is started, all the rgb images rendered will be recorded internally
cam.start_recording()

for i in range(120):
    scene.step()

    # change camera position
    cam.set_pose(
        pos    = (3.0 * np.sin(i / 60), 3.0 * np.cos(i / 60), 2.5),
        lookat = (0, 0, 0.5),
    )
    
    cam.render()

# stop recording and save video. If `filename` is not specified, a name will be auto-generated using the caller file name.
cam.stop_recording(save_to_filename='logs/genesis/video.mp4', fps=60)