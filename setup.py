from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as f:
    long_description = f.read()

with open("requirements.txt") as f:
    requirements = [line.strip() for line in f if line.strip() and not line.startswith("#")]

setup(
    name="multiversity",
    version="1.0.0",
    author="Mauro Nievas Offidani",
    description="A Python library for creating customized subsets of the MultiCaRe Dataset",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/mauro-nievoff/multiversity",
    packages=find_packages(),
    package_data={
        "multiversity": ["data/*.owx", "data/*.csv"],
    },
    install_requires=requirements,
    python_requires=">=3.8",
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: CC0 1.0 Universal (CC0 1.0) Public Domain Dedication",
        "Operating System :: OS Independent",
        "Topic :: Scientific/Engineering :: Medical Science Apps.",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    keywords="medical AI healthcare NLP clinical dataset multimodal",
)
