# Robotics Visualisation Tools

Camera projection, trajectory overlays, bird's-eye views and 3D boxes.

## Installation

Python 3.10 or newer. From this checkout, run

    python -m pip install .

The core runs on the CPU. Optional OpenGL rendering needs a display and system OpenGL libraries.

    python -m pip install '.[opengl]'

## Standalone demo

Create an image from synthetic data without opening a window.

    python -m robotics_visualisation --output demo.png

For the interactive OpenCV demo, run python -m robotics_visualisation and press q to exit.
Caches use ROBOTICS_VISUALISATION_CACHE_DIR or XDG_CACHE_HOME/robotics_visualisation, defaulting to
~/.cache/robotics_visualisation. An unavailable disk cache falls back to in-memory rendering.

The local schemas package includes the protobuf definitions and generated Python
modules. It needs no separate repository, compiler or private package feed.
Project-owned visualization code and the bundled schemas are available under the [Unlicense](LICENSE).
See [Third-party notices](THIRD_PARTY_NOTICES.md) for upstream terms and exclusions.

## Development

    python -m pip install '.[test]' build
    python -m pytest -q
    python -m build

## Usage

### CLI Demo

You can run the demo and refer to `cli.py` on how to use the library.
```bash
$ python -m robotics_visualisation
#or
$ robotics-visualise
```

### plot_trajectories
Following is an example to plot out a trajectory.

```py
from robotics_visualisation.trajectory import plot_trajectories
from robotics_visualisation.camera import estimate_intrinsics
import numpy as np
import cv2

height, width = 256, 512
fov_x = 60
fov_y = 30
offsets = (0.0, 1.5, 1.5)

img = np.zeros((height, width, 3), dtype=np.uint8)
trajectory_1 = np.array([
    [0, 2],
    [0, 4],
    [0, 6],
    [0, 8],
    [0, 10],
])
trajectory_2 = np.array([
    [0.1, 2],
    [0.2, 4],
    [0.3, 6],
    [0.4, 8],
    [0.5, 10],
])
trajectories = [trajectory_1, trajectory_2]

colors = [
    (0, 255, 0),  # Green
    (0, 0, 255),  # Red
]

# 3x3 matrix
intrinsic_matrix = estimate_intrinsics(
    fov_x=fov_x,
    fov_y=fov_y,
    height=height,
    width=width,
)

# 4x4 matrix
extrinsic_matrix = np.array(
    [
        [1, 0, 0, offsets[0]],
        [0, 1, 0, offsets[1]],
        [0, 0, 1, offsets[2]],
        [0, 0, 0, 1],
    ]
)

img_trajectory, bev_image = plot_trajectories(
    frame_img=img,
    trajectories=trajectories,
    intrinsic_matrix=intrinsic_matrix,
    extrinsic_matrix=extrinsic_matrix,
    colors=colors,
)

vis = np.hstack((img_trajectory, bev_image))

cv2.imwrite("visual.png", vis)
```

### plot_trajectories_bev

Following is an example to plot out only a BEV trajectory.

```py
from robotics_visualisation.trajectory import plot_trajectories_bev
import numpy as np
import cv2

height, width = 256, 512

trajectory_1 = np.array([
    [0, 2],
    [0, 4],
    [0, 6],
    [0, 8],
    [0, 10],
])
trajectory_2 = np.array([
    [0.1, 2],
    [0.2, 4],
    [0.3, 6],
    [0.4, 8],
    [0.5, 10],
])
trajectories = [trajectory_1, trajectory_2]

colors = [
    (0, 255, 0),  # Green
    (0, 0, 255),  # Red
]

bev_image = plot_trajectories_bev(
    trajectories=trajectories,
    image_size=(width, height),
    colors=colors,
)

cv2.imwrite("visual.png", bev_image)
```

### draw_grid and draw_grid_bev

You can traw the grid by enabling the `draw_grid` and `draw_grid_bev` flags in the trajectory plotting functions. Following is an example.

![demo_grid](media/demo_grid.gif)

```py
# Similar setup as the plot_trajectories example
# ...
img_trajectory, bev_image = plot_trajectories(
    frame_img=img,
    trajectories=trajectories,
    intrinsic_matrix=intrinsic_matrix,
    extrinsic_matrix=extrinsic_matrix,
    colors=colors,
    draw_grid=True,
    draw_grid_bev=True,
)

```

### draw_3d_box and draw_bbox3d_bev

Following is an example to plot out a 3D bounding box.

```py
from robotics_visualisation.bbox3d import draw_3d_box, draw_bbox3d_bev, project_3d
from robotics_visualisation.camera import estimate_intrinsics
import numpy as np
import cv2

height, width = 256, 512
fov_x = 60
fov_y = 30

# 3x3 matrix
intrinsic_matrix = estimate_intrinsics(
    fov_x=fov_x,
    fov_y=fov_y,
    height=height,
    width=width,
)

img_bbox = np.zeros((height, width, 3), dtype=np.uint8)
img_bbox_bev = np.ones((height, width, 3), dtype=np.uint8) * 255

x3d = 1.5
y3d = 0.0
z3d = 10.0
w3d = 1.0
h3d = 1.5
l3d = 2.5
ry3d = theta * 3

verts_cur, _ = project_3d(
    intrinsic_matrix=intrinsic_matrix,
    x3d=x3d,
    y3d=y3d,
    z3d=z3d,
    w3d=w3d,
    h3d=h3d,
    l3d=l3d,
    ry3d=ry3d,
    return_3d=True,
)
draw_3d_box(
    img_bbox,
    verts_cur,
    color=(0, 0, 255),
    thickness=2,
)
draw_bbox3d_bev(
    img_bbox_bev,
    z3d=z3d,
    l3d=l3d,
    w3d=w3d,
    x3d=x3d,
    ry3d=ry3d,
    color=(0, 0, 255),
    scale=12,
    thickness=2,
    text=None,
)

img_bbox = np.hstack((img_bbox, img_bbox_bev))

cv2.imwrite("visual.png", img_bbox)
```

## Coordinate Frames

Camera Image 2D Coordinate Frame
- x: Right
- y: Down

Camera 3D Coordinate Frame
- x: Right
- y: Down
- z: Forward

Car Coordinate Frame (NuScenes)
- x: Forward
- y: Left
- z: Up

Car Coordinate Frame (Carla) (Left Coordinates System)
- x: Forward
- y: Right
- z: Up
- Source: https://github.com/autonomousvision/carla_garage/blob/main/docs/coordinate_systems.md

## Features

- [x] Camera Intrinsics Estimation
- [x] Projection from 3D to 2D
- [x] Trajectory on Camera Visualization
- [x] Trajectory on BEV Visualization
- [x] BBox 3D on Camera Visualization
- [x] BBox 3D on BEV Visualization

## Development

Read the [CONTRIBUTING.md](CONTRIBUTING.md) file.

Following is a quick setup guide

```bash
make virtualenv
source .venv/bin/activate
make install
```

Make sure to run the following before pushing any changes

```bash
make fmt
make lint
make test
```