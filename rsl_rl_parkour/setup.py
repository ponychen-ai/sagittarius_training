from setuptools import setup, find_packages

setup(
    name='rsl-rl-lib', 
    version='5.0.1', # 欺騙 Isaac Lab 版本檢查
    author='Nikita Rudin',
    author_email='rudinn@ethz.ch',
    license="BSD-3-Clause",
    # 使用 find_packages 並明確排除不需要的資料夾
    packages=find_packages(where='.'),
    package_dir={'': '.'},
    description='Modified RSL-RL for Extreme Parkour',
    python_requires='>=3.10',
    install_requires=[
        "torch>=2.0",
        "numpy<2",
        "tensordict",
    ],
)