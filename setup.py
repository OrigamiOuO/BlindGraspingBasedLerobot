"""Setup script for FullTacSys."""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="fulltac_sys",
    version="1.0.0",
    author="FullTacSys Team",
    description="Blind Grasping with Tactile Sensing using Leap Hand + xArm6",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/your-org/FullTacSys",
    packages=find_packages(include=["fulltac_sys", "fulltac_sys.*"]),
    python_requires=">=3.9",
    install_requires=[
        "numpy",
        "scipy",
        "torch",
        "torchvision",
        "mujoco>=3.0",
        "dm_control",
        "gymnasium",
        "opencv-python-headless",
        "imageio",
        "matplotlib",
        "pandas",
        "tqdm",
        "trimesh",
        "transforms3d",
        "PyYAML",
        "absl-py",
        "ml_collections",
        "einops",
        "wandb",
        "jax",
        "jaxlib",
        "brax",
    ],
    extras_require={
        "lerobot": ["lerobot"],
        "dev": ["pytest", "pytest-cov", "black", "isort"],
    },
    package_data={
        "fulltac_sys": [
            "env/dm_control_suite/xmls/**/*.xml",
            "env/dm_control_suite/xmls/common/*.xml",
            "env/locomotion/**/xmls/**/*.xml",
            "env/locomotion/**/xmls/**/*.stl",
            "env/locomotion/**/xmls/**/*.obj",
            "env/manipulation/**/xmls/**/*.xml",
            "env/manipulation/**/xmls/**/*.stl",
            "env/manipulation/**/xmls/**/*.obj",
            "env/manipulation/**/xmls/**/*.png",
            "env/manipulation/**/xmls/**/*.mtl",
            "env/pts/*.txt",
            "tactile_sim/*.npy",
            "tactile_sim/config/*.json",
            "tactile_sim/urdf/**/*",
        ],
    },
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: Apache Software License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
)
