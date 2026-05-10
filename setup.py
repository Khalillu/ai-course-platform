from setuptools import setup, find_packages

with open("README-zh.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="ai-course-platform",
    version="0.1.0",
    description="基于AWDP与多AI技术融合的高校课程差异化与个性化服务系统",
    long_description=long_description,
    long_description_content_type="text/markdown",
    author="Lu Xiaofeng",
    author_email="18929870823@email.com",
    url="https://github.com/luxiaofeng/ai-course-platform",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.10",
    install_requires=[
        "torch>=2.0.0",
        "numpy>=1.24.0",
        "pandas>=2.0.0",
        "scikit-learn>=1.3.0",
        "transformers>=4.36.0",
        "py2neo>=2021.2.3",
        "neo4j>=5.14.0",
        "fastapi>=0.104.0",
        "uvicorn>=0.24.0",
        "pyyaml>=6.0",
    ],
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Education",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3.10",
        "Topic :: Education :: Computer Aided Instruction (CAI)",
    ],
    entry_points={
        "console_scripts": [
            "ai-course=main:cli",
        ],
    },
)
