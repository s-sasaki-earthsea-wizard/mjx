# RL training environment for mjx
#
# Extends the mjx-py image (docker/Dockerfile.py) with PyTorch (CPU).
# Kept separate so the test image stays lean.
#
# Build (requires the mjx-py image to exist first):
#   make docker-rl-image
# Train:
#   make docker-rl-train ARGS="--games 1000"

FROM mjx-py

COPY requirements-rl.txt /tmp/
RUN pip install --no-cache-dir -r /tmp/requirements-rl.txt

WORKDIR /work
