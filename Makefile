clean:
	rm -rf .cache
	rm -rf venv
	rm -rf examples/venv
	rm -rf cmake-build-debug
	rm -rf cmake-build-mjxdebug
	rm -rf build
	rm -rf docker-build
	rm -rf dist
	rm -rf include/mjx/internal/mjx.grpc.pb.cc
	rm -rf include/mjx/internal/mjx.grpc.pb.h
	rm -rf include/mjx/internal/mjx.pb.cc
	rm -rf include/mjx/internal/mjx.pb.h
	rm -rf mjx.egg-info
	rm -rf external/*-build
	rm -rf external/*-subbuild
	rm -rf tests_cpp/external/*-build
	rm -rf tests_cpp/external/*-subbuild rm -rf .pytest_cache rm -rf __pycache__ 
	rm -rf mjx/__pycache__
	rm -rf mjx/converter/__pycache__
	rm -rf mjx/visualizer/__pycache__
	rm -rf mjxproto/__pycache__
	rm -rf tests_py/__pycache__
	rm -rf examples/__pycache__

venv:
	python3 -m venv venv
	venv/bin/python3 -m pip install --upgrade pip
	venv/bin/python3 -m pip install -r requirements.txt
	venv/bin/python3 -m pip install -r requirements-dev.txt

build: include/mjx/* include/mjx/internal/* tests_cpp/* 
	mkdir -p build && cd build && cmake .. -DMJX_BUILD_BOOST=OFF -DMJX_BUILD_GRPC=OFF -DMJX_BUILD_TESTS=ON && make -j

cpp-build: build

cpp-test: build
	./build/tests_cpp/mjx_tests_cpp

DOCKER_CPP_IMAGE = mjx-cpp
DOCKER_CPP_RUN = docker run --rm -v $(CURDIR):/work -e HOME=/tmp --user $(shell id -u):$(shell id -g) $(DOCKER_CPP_IMAGE)

docker-cpp-image:
	docker build -t $(DOCKER_CPP_IMAGE) -f docker/Dockerfile.cpp .

docker-cpp-build: docker-cpp-image
	$(DOCKER_CPP_RUN) bash -c "cmake -S /work -B /work/docker-build -DMJX_BUILD_BOOST=OFF -DMJX_BUILD_GRPC=OFF -DMJX_BUILD_TESTS=ON && cmake --build /work/docker-build -j"

docker-cpp-test: docker-cpp-build
	$(DOCKER_CPP_RUN) /work/docker-build/tests_cpp/mjx_tests_cpp

DOCKER_PY_IMAGE = mjx-py
DOCKER_PY_RUN = docker run --rm -v $(CURDIR):/work -e HOME=/tmp --user $(shell id -u):$(shell id -g) $(DOCKER_PY_IMAGE)
DOCKER_PY_PATH = PYTHONPATH=/work:/work/docker-build/pylib

docker-py-image:
	docker build -t $(DOCKER_PY_IMAGE) -f docker/Dockerfile.py .

docker-py-proto: docker-py-image
	$(DOCKER_PY_RUN) python -m grpc_tools.protoc -I include/mjx/internal --python_out=./mjxproto/ --grpc_python_out=./mjxproto/ --mypy_out=./mjxproto/ mjx.proto

docker-py-build: docker-py-image
	git submodule update --init pybind11
	$(DOCKER_PY_RUN) bash -c "MJX_BUILD_BOOST=OFF MJX_BUILD_GRPC=OFF python setup.py build_ext --build-lib docker-build/pylib"

docker-py-test: docker-py-build
	$(DOCKER_PY_RUN) bash -c "$(DOCKER_PY_PATH) python -m pytest tests_py --import-mode=importlib"

# Render a saved round record as step-by-step SVG frames + index.html flipbook.
# Usage: make docker-py-replay RECORD=washizu_logs/game017_round01.json
docker-py-replay: docker-py-build
ifndef RECORD
	$(error RECORD is not set. Usage: make docker-py-replay RECORD=washizu_logs/gameXXX_roundYY.json)
endif
	$(DOCKER_PY_RUN) bash -c "$(DOCKER_PY_PATH) python examples/washizu_replay.py $(RECORD)"

DOCKER_RL_IMAGE = mjx-rl
# Pass WANDB_NETRC only for commands that need W&B authentication. The
# credential file is mounted read-only at runtime and is never copied into
# the image or passed as an environment variable.
WANDB_NETRC ?=
comma := ,
WANDB_NETRC_PATH = $(abspath $(patsubst ~/%,$(HOME)/%,$(WANDB_NETRC)))
WANDB_AUTH_ARGS = $(if $(strip $(WANDB_NETRC)),--mount type=bind$(comma)src=$(WANDB_NETRC_PATH)$(comma)dst=/run/secrets/wandb-netrc$(comma)readonly -e NETRC=/run/secrets/wandb-netrc)
# Single-thread torch: the policy MLP is tiny, so OMP worker threads only add
# sync overhead (measured 1.36 -> 3.0 games/s) and starve concurrent runs.
DOCKER_RL_RUN = docker run --rm -v $(CURDIR):/work $(WANDB_AUTH_ARGS) -e HOME=/tmp -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 --user $(shell id -u):$(shell id -g) $(DOCKER_RL_IMAGE)

# Build the RL training image (mjx-py + PyTorch CPU)
docker-rl-image: docker-py-image
	docker build -t $(DOCKER_RL_IMAGE) -f docker/Dockerfile.rl .

# Train the Washizu REINFORCE agent.
# Usage: make docker-rl-train ARGS="--games 1000 --seed 42"
# Online W&B:
#   make docker-rl-train WANDB_NETRC=~/.config/wandb/mjx.netrc ARGS="--wandb-mode online"
# Offline W&B (no credential mount needed):
#   make docker-rl-train ARGS="--wandb-mode offline"
docker-rl-train: docker-rl-image docker-py-build
	$(DOCKER_RL_RUN) bash -c "$(DOCKER_PY_PATH) python examples/washizu_rl.py $(ARGS)"

# Upload one or more offline W&B runs after training.
# Usage: make docker-rl-wandb-sync RUN=rl_runs/<run>/wandb WANDB_NETRC=~/.config/wandb/mjx.netrc
docker-rl-wandb-sync: docker-rl-image
ifndef RUN
	$(error RUN is not set. Usage: make docker-rl-wandb-sync RUN=rl_runs/<run>/wandb WANDB_NETRC=~/.config/wandb/mjx.netrc)
endif
ifeq ($(strip $(WANDB_NETRC)),)
	$(error WANDB_NETRC is not set)
endif
	$(DOCKER_RL_RUN) wandb sync $(RUN)

# Plot learning curves from a training run's metrics.jsonl.
# Usage: make docker-rl-plot RUN=rl_runs/<run-name>
docker-rl-plot: docker-rl-image
ifndef RUN
	$(error RUN is not set. Usage: make docker-rl-plot RUN=rl_runs/<run-name>)
endif
	$(DOCKER_RL_RUN) bash -c "$(DOCKER_PY_PATH) python examples/washizu_rl_plot.py $(RUN)"

# BC training is batched supervised learning, so unlike the RL loop it
# benefits from a few OMP threads. Override with BC_THREADS=n.
BC_THREADS ?= 4
DOCKER_RL_BC_RUN = docker run --rm -v $(CURDIR):/work -e HOME=/tmp -e OMP_NUM_THREADS=$(BC_THREADS) -e MKL_NUM_THREADS=$(BC_THREADS) --user $(shell id -u):$(shell id -g) $(DOCKER_RL_IMAGE)

# Generate behavior-cloning teacher data from ShantenAgent self-play.
# Usage: make docker-rl-bc-data ARGS="--games 5000 --seed 42"
docker-rl-bc-data: docker-rl-image docker-py-build
	$(DOCKER_RL_RUN) bash -c "$(DOCKER_PY_PATH) python examples/washizu_bc_data.py $(ARGS)"

# Pretrain the policy by behavior cloning on generated teacher data.
# Usage: make docker-rl-bc-train ARGS="bc_data/<dataset> --epochs 10"
docker-rl-bc-train: docker-rl-image
	$(DOCKER_RL_BC_RUN) bash -c "$(DOCKER_PY_PATH) python examples/washizu_bc.py $(ARGS)"

# Evaluate a frozen checkpoint or rule agent (win/rd, tenpai@draw, deal-ins, bootstrap CIs).
# Usage: make docker-rl-eval ARGS="bc_runs/<run>/latest.pt --opponents shanten"
# Bot reference point: make docker-rl-eval ARGS="shanten --opponents washizu-defensive"
docker-rl-eval: docker-rl-image
	$(DOCKER_RL_RUN) bash -c "$(DOCKER_PY_PATH) python examples/washizu_eval.py $(ARGS)"

# Forgetting odometer: drift of fine-tune checkpoints from their BC init.
# Usage: make docker-rl-drift ARGS="rl_runs/<run> --init bc_runs/<run>/latest.pt --bc-data bc_data/<dataset>"
docker-rl-drift: docker-rl-image
	$(DOCKER_RL_BC_RUN) bash -c "$(DOCKER_PY_PATH) python examples/washizu_bc_drift.py $(ARGS)"

cpp-fmt:
	clang-format -i include/mjx/*.h include/mjx/*.cpp
	clang-format -i include/mjx/internal/*.h include/mjx/internal/*.cpp
	clang-format -i tests_cpp/*.cpp

dist: setup.py include/mjx/* include/mjx/internal/* mjx/* mjx/visualizer/* include/mjx/internal/mjx.proto
	which python3
	git submodule update --init
	export MJX_BUILD_BOOST=OFF && export MJX_BUILD_GRPC=OFF && python3 setup.py sdist && python3 setup.py install

py-build: dist

py-test: dist
	python3 -m pytest tests_py --import-mode=importlib 

py-fmt:
	black mjx tests_py 
	blackdoc mjx tests_py 
	isort mjx tests_py 

py-check:
	black --check --diff mjx tests_py 
	blackdoc --check mjx tests_py 
	isort --check --diff mjx tests_py 
	flake8 --config pyproject.toml --ignore E203,E501,W503 mjx # tests_py examples scripts
	# mypy --config pyproject.toml mjx

.PHONY: clean cpp-build cpp-test cpp-fmt docker-cpp-image docker-cpp-build docker-cpp-test docker-py-replay docker-rl-image docker-rl-train docker-rl-wandb-sync docker-rl-plot docker-rl-bc-data docker-rl-bc-train docker-rl-eval docker-rl-drift py-fmt py-check py-test
