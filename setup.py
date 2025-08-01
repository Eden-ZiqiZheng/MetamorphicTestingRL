from setuptools import setup, find_packages

setup(
    name="mt_rl",
    version="0.1.0",
    packages=find_packages(),
    install_requires=[
        "torch",
        "gymnasium",
        "highway-env",
        "stable-baselines3",
    ],
    python_requires=">=3.7",
) 