from setuptools import setup, find_packages

setup(
    name="wf-edgecount-ai",
    version="0.1.0",
    description="Explainable few-shot anomaly detection using Weighted Frequency-Pruned EdgeCount",
    author="jin woo",
    url="https://github.com/jinwoo/wf-edgecount-ai",
    packages=find_packages(),
    install_requires=[
        "networkx>=2.5",
        "numpy>=1.19.0",
        "scikit-learn>=0.24.0",
        "matplotlib>=3.3.0",
    ],
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    python_requires=">=3.7",
)
