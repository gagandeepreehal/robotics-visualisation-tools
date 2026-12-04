"""Python setup.py for robotics_visualisation package"""
import io
import os
from setuptools import find_packages, setup


def read(*paths, **kwargs):
    """Read the contents of a text file safely.
    >>> read("robotics_visualisation", "VERSION")
    '0.1.0'
    >>> read("README.md")
    ...
    """

    content = ""
    with io.open(
        os.path.join(os.path.dirname(__file__), *paths),
        encoding=kwargs.get("encoding", "utf8"),
    ) as open_file:
        content = open_file.read().strip()
    return content


def read_requirements(path):
    return [
        line.strip()
        for line in read(path).split("\n")
        if not line.startswith(('"', "#", "-", "git+"))
    ]


setup(
    name="robotics-visualisation-tools",
    version=read("robotics_visualisation", "VERSION"),
    description="Camera projection, trajectory and 3D visualization utilities",
    url="https://github.com/gagandeepreehal/robotics-visualisation-tools/",
    long_description=read("README.md"),
    long_description_content_type="text/markdown",
    author="Aditya Nalgunda Ganesh",
    license="Unlicense AND MIT AND BSD-2-Clause",
    license_files=["LICENSE", "THIRD_PARTY_NOTICES.md", "licenses/*.txt", "schemas/LICENSE"],
    python_requires=">=3.10",
    packages=find_packages(exclude=["tests", ".github"]),
    install_requires=read_requirements("requirements.txt"),
    entry_points={
        "console_scripts": ["robotics-visualise = robotics_visualisation.__main__:main"]
    },
    extras_require={"test": read_requirements("requirements-test.txt"), "opengl": ["PyOpenGL", "glfw"]},
    package_data={
        "": ["*.gif", "*.png"],
        "schemas": ["*.proto", "LICENSE", "README.md"],
    },
)
