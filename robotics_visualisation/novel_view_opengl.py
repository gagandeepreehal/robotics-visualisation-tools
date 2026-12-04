"""
Computes the novel view from the given transformation matrix.
Uses the RGB image for color, depth map for 3D scene understanding.
OpenGL used for the ray tracing
"""

import ctypes
from typing import Tuple

import glfw
import numpy as np
from OpenGL.GL import GL_BACK  # GL_DEPTH_TEST,
from OpenGL.GL import GL_COLOR_BUFFER_BIT  # glEnable,
from OpenGL.GL import (
    GL_ARRAY_BUFFER,
    GL_COMPILE_STATUS,
    GL_DEPTH_BUFFER_BIT,
    GL_DEPTH_COMPONENT,
    GL_FALSE,
    GL_FLOAT,
    GL_FRAGMENT_SHADER,
    GL_LINK_STATUS,
    GL_NO_ERROR,
    GL_POINTS,
    GL_RGB,
    GL_STATIC_DRAW,
    GL_TRUE,
    GL_UNSIGNED_BYTE,
    GL_VERTEX_SHADER,
    OpenGL,
    glAttachShader,
    glBindBuffer,
    glBindVertexArray,
    glBufferData,
    glClear,
    glClearColor,
    glCompileShader,
    glCreateProgram,
    glCreateShader,
    glDeleteShader,
    glDrawArrays,
    glEnableVertexAttribArray,
    glGenBuffers,
    glGenVertexArrays,
    glGetError,
    glGetProgramInfoLog,
    glGetProgramiv,
    glGetShaderInfoLog,
    glGetShaderiv,
    glGetUniformLocation,
    glLinkProgram,
    glPointSize,
    glReadBuffer,
    glReadPixels,
    glShaderSource,
    glUniformMatrix4fv,
    glUseProgram,
    glVertexAttribPointer,
    glViewport,
)

from .camera import project_image_to_world


def initialize_window(width: int, height: int) -> glfw._GLFWwindow:
    if not glfw.init():
        return None
    window = glfw.create_window(
        width, height, "Novel View Synthesis", None, None
    )
    if not window:
        glfw.terminate()
        return None
    glfw.make_context_current(window)
    return window


def create_buffers(
    image: np.ndarray,
    depth: np.ndarray,
    intrinsics: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    H, W, _ = image.shape
    points, colors = project_image_to_world(image, depth, intrinsics)

    print("points", points.shape, points.dtype, (points.min(), points.max()))
    print("colors", colors.shape, colors.dtype, (colors.min(), colors.max()))

    colors = colors.astype(np.float32) / 255.0

    # Create buffer objects
    vao: np.ndarray = glGenVertexArrays(1)
    glBindVertexArray(vao)

    vbo: np.ndarray = glGenBuffers(2)

    # Points VBO
    glBindBuffer(GL_ARRAY_BUFFER, vbo[0])
    glBufferData(GL_ARRAY_BUFFER, points.nbytes, points, GL_STATIC_DRAW)
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 0, None)
    glEnableVertexAttribArray(0)

    # Colors VBO
    glBindBuffer(GL_ARRAY_BUFFER, vbo[1])
    glBufferData(GL_ARRAY_BUFFER, colors.nbytes, colors, GL_STATIC_DRAW)
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 0, None)
    glEnableVertexAttribArray(1)

    glBindBuffer(GL_ARRAY_BUFFER, 0)
    glBindVertexArray(0)

    return vao, vbo


# Vertex Shader
vertex_shader = """
#version 330 core

layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aColor;

out vec3 ourColor;

uniform mat4 mvp;

void main()
{
    gl_Position = vec4(aPos, 1.0);
    ourColor = aColor;
}
"""

# Fragment Shader
fragment_shader = """
#version 330 core

in vec3 frag_color;
out vec4 color;

void main() {
    color = vec4(frag_color, 1.0);
}
"""


def create_shader_program(vs: str, fs: str) -> ctypes.c_uint:
    program: ctypes.c_uint = glCreateProgram()

    vs_id: int = compile_shader(vs, GL_VERTEX_SHADER)
    fs_id: int = compile_shader(fs, GL_FRAGMENT_SHADER)

    glAttachShader(program, vs_id)
    glAttachShader(program, fs_id)
    glLinkProgram(program)

    if glGetProgramiv(program, GL_LINK_STATUS) != GL_TRUE:
        raise RuntimeError(glGetProgramInfoLog(program))

    glDeleteShader(vs_id)
    glDeleteShader(fs_id)

    return program


def compile_shader(
    source: str, shader_type: OpenGL.constant.IntConstant
) -> int:
    shader: int = glCreateShader(shader_type)
    glShaderSource(shader, source)
    glCompileShader(shader)
    if glGetShaderiv(shader, GL_COMPILE_STATUS) != GL_TRUE:
        raise RuntimeError(glGetShaderInfoLog(shader))

    return shader


def render_scene(
    vao: np.ndarray,
    program: ctypes.c_uint,
    mvp: np.ndarray,
    num_points: int,
):
    glClearColor(1.0, 1.0, 1.0, 1.0)
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

    glUseProgram(program)

    mvp_loc = glGetUniformLocation(program, "mvp")
    glUniformMatrix4fv(mvp_loc, 1, GL_FALSE, mvp)

    glBindVertexArray(vao)

    glPointSize(5.0)
    glDrawArrays(GL_POINTS, 0, num_points)

    glBindVertexArray(0)
    glUseProgram(0)

    error = glGetError()
    if error != GL_NO_ERROR:
        print(f"OpenGL error: {error}")


def read_color_depth_buffers(
    width: int, height: int
) -> Tuple[np.ndarray, np.ndarray]:
    # Read the color buffer
    glReadBuffer(GL_BACK)
    color_buffer = glReadPixels(0, 0, width, height, GL_RGB, GL_UNSIGNED_BYTE)
    color_image = np.frombuffer(color_buffer, dtype=np.uint8).reshape(
        (height, width, 3)
    )

    # Read the depth buffer
    depth_buffer = glReadPixels(
        0, 0, width, height, GL_DEPTH_COMPONENT, GL_FLOAT
    )
    depth_image = np.frombuffer(depth_buffer, dtype=np.float32).reshape(
        (height, width)
    )

    # Copy is done to make them writable
    return color_image.copy(), depth_image.copy()


def align_coordinate_systems(transform_matrix):
    # Create a matrix to flip y and z axes
    flip_yz = np.array(
        [[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]]
    )

    # Apply this transformation before any other transformations
    return np.dot(transform_matrix, flip_yz)


def create_perspective_matrix(fov, aspect_ratio, znear, zfar):
    h = np.tan(np.radians(fov / 2))
    w = h * aspect_ratio
    return np.array(
        [
            [1 / w, 0, 0, 0],
            [0, 1 / h, 0, 0],
            [
                0,
                0,
                -(zfar + znear) / (zfar - znear),
                -2 * zfar * znear / (zfar - znear),
            ],
            [0, 0, -1, 0],
        ],
        dtype=np.float32,
    )


def create_view_matrix(camera_pos, target, up):
    z = camera_pos - target
    z = z / np.linalg.norm(z)
    x = np.cross(up, z)
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)

    return np.array(
        [
            [x[0], x[1], x[2], -np.dot(x, camera_pos)],
            [y[0], y[1], y[2], -np.dot(y, camera_pos)],
            [z[0], z[1], z[2], -np.dot(z, camera_pos)],
            [0, 0, 0, 1],
        ],
        dtype=np.float32,
    )


def novel_view(
    image: np.ndarray,
    depth: np.ndarray,
    trajectory: np.ndarray,
    intrinsic_matrix: np.ndarray,
    transform_matrix: np.ndarray,
    fov: float = 60.0,
    znear: float = 0.1,
    zfar: float = 500.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Computes the novel view from the given transformation matrix.
    Camera Image 2D Coordinate Frame
    - x: Right
    - y: Down

    Camera 3D Coordinate Frame
    - x: Right
    - y: Down
    - z: Forward


    Args:
        image (np.ndarray): (HxWx3) uint8 RGB image.
        depth (np.ndarray): (HxW) float32 depth map in meters.
        trajectory (np.ndarray): (Nx2) meters BEV trajectory \
            [(x1,z1),...,(xn,zn)].
        intrinsic_matrix (np.ndarray): (3x3) camera intrinsic matrix.
        transform_matrix (np.ndarray): (4x4) 3D transform augmentation matrix.

    Returns:
        Tuple[np.ndarray, np.ndarray, np.ndarray]: transformed \
            image, depth, and trajectory.
    """
    height, width = image.shape[:2]
    aspect_ratio = width / height
    num_points = height * width

    window = initialize_window(width, height)
    if not window:
        raise Exception("OpenGL context and window creation failed")

    # Create OpenGL buffers and load data
    vao, vbo = create_buffers(image, depth, intrinsic_matrix)

    # Create and compile shaders
    program: ctypes.c_uint = create_shader_program(
        vertex_shader, fragment_shader
    )

    # Setup OpenGL viewport
    glViewport(0, 0, width, height)
    # glEnable(GL_DEPTH_TEST)

    # Create perspective matrix
    perspective_matrix = create_perspective_matrix(
        fov, aspect_ratio, znear, zfar
    )

    # Create view matrix (assuming camera at origin looking down -z axis)
    camera_pos = np.array([0, 0, 0], dtype=np.float32)
    target = np.array([0, 0, -1], dtype=np.float32)
    up = np.array([0, 1, 0], dtype=np.float32)
    view_matrix = create_view_matrix(camera_pos, target, up)

    # Combine matrices
    mvp_matrix = perspective_matrix @ view_matrix @ transform_matrix

    # Render the scene from the novel viewpoint
    render_scene(vao, program, mvp_matrix, num_points)

    # Swap buffers to ensure rendering is complete
    # Show the window for 1 second
    glfw.show_window(window)
    glfw.swap_buffers(window)
    import time

    time.sleep(1)

    # Read back the rendered color and depth image
    color_image, depth_image = read_color_depth_buffers(width, height)

    # Clean up and close the OpenGL context
    glfw.terminate()

    # Apply the transform to the trajectory
    trajectory_homo = np.hstack(
        (
            trajectory[:, [0]],
            np.zeros((trajectory.shape[0], 1)),
            trajectory[:, [1]],
            np.ones((trajectory.shape[0], 1)),
        )
    )
    trajectory_transformed_homo = (transform_matrix @ trajectory_homo.T).T
    trajectory_transformed = np.hstack(
        (
            trajectory_transformed_homo[:, [0]],
            trajectory_transformed_homo[:, [2]],
        )
    )

    print(
        "color_image",
        color_image.dtype,
        color_image.min(),
        color_image.max(),
        color_image.shape,
    )
    print(
        "depth_image",
        depth_image.dtype,
        depth_image.min(),
        depth_image.max(),
        depth_image.shape,
    )

    return color_image, depth_image, trajectory_transformed
