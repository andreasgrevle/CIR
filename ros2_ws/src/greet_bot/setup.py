from glob import glob

from setuptools import find_packages, setup

package_name = "greet_bot"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", glob("launch/*.launch.py")),
        ("share/" + package_name + "/config", glob("config/*.yaml")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    description="Webcam greeting agent for the CIR-MAI project",
    license="MIT",
    entry_points={
        "console_scripts": [
            "camera = greet_bot.camera_node:main",
            "perception = greet_bot.perception_node:main",
            "sim_people = greet_bot.sim_people_node:main",
            "engagement = greet_bot.engagement_node:main",
            "policy = greet_bot.policy_node:main",
            "face = greet_bot.face_node:main",
            "logger = greet_bot.logger_node:main",
        ],
    },
)
