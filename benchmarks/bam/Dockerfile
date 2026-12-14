# quadrat's loader in its three alignment modes, and the reference readers,
# on Linux, for runs under hard cgroup limits.
# Build from the repository root:
#   docker build -f benchmarks/bam/Dockerfile -t quadrat-bambench .
FROM python:3.12-slim

# git, for the giql pin pyproject.toml names by commit.
RUN apt-get update && apt-get install -y --no-install-recommends git \
 && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir uv==0.9.5
ENV VIRTUAL_ENV=/venv PATH=/venv/bin:$PATH UV_LINK_MODE=copy
RUN uv venv /venv

# CPU torch first, so nothing below pulls a CUDA build.
RUN uv pip install --no-cache torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu

# quadrat from this checkout with the pileup extra, which every alignment
# mode needs, and pysam, which the bam reference reader reads BAMs through.
COPY pyproject.toml README.md LICENSE /src/quadrat/
COPY build-hooks /src/quadrat/build-hooks
COPY src /src/quadrat/src
RUN uv pip install --no-cache "/src/quadrat[pileup]" pysam==0.24.1

# The harness is mounted at /harness by run_grid.py; this copy is for runs
# that do not mount it.
COPY benchmarks/bam/*.py /harness/
WORKDIR /harness
