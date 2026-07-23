# Python environment for mjx
#
# Provides Python 3.10 (matching the supported cp37-cp311 wheel range)
# with the pinned dependencies plus the toolchain to build the _mjx
# pybind11 module against apt-packaged gRPC/protobuf, like
# docker/Dockerfile.cpp does for the C++ tests.
#
# Build:
#   docker build -t mjx-py -f docker/Dockerfile.py .
# Build _mjx and run Python tests:
#   make docker-py-build
#   make docker-py-test

FROM python:3.10-bookworm

ARG DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
  build-essential \
  cmake \
  git \
  libboost-dev \
  libprotobuf-dev \
  protobuf-compiler \
  protobuf-compiler-grpc \
  libgrpc++-dev \
  && rm -rf /var/lib/apt/lists/*

# Two separate installs on purpose, mirroring the CI workflows:
# grpcio-tools==1.49.1 requires protobuf>=4.21 and conflicts with the
# protobuf==3.20.2 pin when resolved together. The dev install wins.
COPY requirements.txt requirements-dev.txt /tmp/
RUN pip install --no-cache-dir -r /tmp/requirements.txt \
  && pip install --no-cache-dir -r /tmp/requirements-dev.txt \
  && pip install --no-cache-dir "mypy-protobuf==3.4.0"  # newer needs protobuf>=5

WORKDIR /work
