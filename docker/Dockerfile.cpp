# C++ build/test environment for mjx
#
# Uses Ubuntu 24.04 apt packages (gRPC 1.51 / protobuf 3.21) instead of
# building gRPC from source like .devcontainer/Dockerfile, so the image
# builds in minutes.
#
# Build:
#   docker build -t mjx-cpp -f docker/Dockerfile.cpp .
# Test:
#   make docker-cpp-test

FROM ubuntu:24.04

ARG DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
  build-essential \
  cmake \
  git \
  ca-certificates \
  libboost-dev \
  libprotobuf-dev \
  protobuf-compiler \
  protobuf-compiler-grpc \
  libgrpc++-dev \
  libgtest-dev \
  && rm -rf /var/lib/apt/lists/*

WORKDIR /work
