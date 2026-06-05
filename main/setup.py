from setuptools import find_packages, setup

setup(
    name="substrate-coevolve",
    version="0.1.0",
    packages=find_packages(),
    install_requires=["torch", "pyyaml"],
)

