# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

EPH (Ensembling Prioritized Hybrid Policies) is a Multi-Agent Pathfinding (MAPF) solution using deep reinforcement learning. The project trains neural networks to solve MAPF problems using DQN-based approaches with communication layers and hybrid guidance strategies (A*, AEP - Agent Eviction Planning).

Published at IROS 2024. Based on DHC/DCC architectures with SCRIMP-style communication.

## Configuration System

The project uses a dynamic configuration system with Hydra:

1. **Config selection**: Set via environment variable `export CONFIG=<config_name>` or by editing `src/config.py`
2. **Default config**: `eph` (loads `configs/eph.py`)
3. **Config structure**: Main config files in `configs/` import common settings from `configs/common/`
   - `common/dqn.py`: Training hyperparameters
   - `common/env.py`: Environment settings (obs_radius, reward function)
   - `common/test.py`: Testing parameters
   - `common/val.py`: Validation settings

4. **Model selection**: Change `model_target` in config file (e.g., `"src.models.eph.Network"` or `"src.models.dcc.Network"`)

## Development Commands

### Installation
```bash
# Create conda environment (optional but recommended)
conda create -n eph python=3.11
conda activate eph

# Install with all dependencies
pip install -e '.[all]'
```

### Training
```bash
python train.py
```
- Uses Ray for distributed training with multiple Actor workers
- Saves models to `saved_models/` directory at intervals defined by `save_interval` in config
- Logs to WandB if `use_wandb=True` in config

### Validation
```bash
python validate.py --checkpoint_path <path> --step <step> --run_id <id> --name <name>
```
- Runs on validation set in `./valid_set/`
- Uses multiprocessing pool for parallel evaluation

### Testing
```bash
python test.py
```
- Tests model at checkpoint 65000 by default (modify in `if __name__ == "__main__"`)
- Loads test data from `test_folder` (default: `./test_set/`)
- Supports ensemble mode: tests multiple inference strategies and selects best result
- Results saved to `./results/` as pickle files

### Data Generation
```bash
# Random maps
cd src/data
python generate_data_random_maps.py --num_instances 100 [--width WIDTH] [--height HEIGHT] [--density DENSITY] [--num_agents NUM_AGENTS]

# Structured maps (MovingAI benchmark)
python generate_data.py --num_instances 100
```

### Code Formatting
```bash
# Uses ruff + black (configured in pyproject.toml)
ruff check .
black .
```

## Architecture

### Key Components

1. **Training Loop** (`train.py`, `src/worker.py`):
   - Ray-based distributed training with Actor-Learner architecture
   - `Actor`: Collects experience via environment interaction
   - `Learner`: Updates network using prioritized experience replay
   - `GlobalBuffer`: Stores transitions with prioritized replay (SumTree)

2. **Environment** (`src/environment.py`):
   - Grid-based MAPF with obstacle density
   - Observation: Local view (radius=4) with 6 channels
   - Actions: [up, down, left, right, stay]
   - Rewards: Configurable in `configs/common/env.py`
   - Supports inference strategies: A* guidance, AEP, hybrid methods

3. **Models** (`src/models/`):
   - `eph.py`: Main EPH network with CommLayer (SCRIMP-style multi-head attention)
   - `dcc.py`: DCC baseline
   - Architecture: CNN encoder + GRU + communication layer + Q-value heads

4. **Inference Strategies** (configured in config files):
   - `use_stepinfer_method`: Enable hybrid guidance
   - `astar_type`: {1: all agents as obstacles, 2: finished agents only, 3: no obstacles, None: disabled}
   - `active_agent_radius`: Radius for A* consideration
   - `use_aep`: Enable Agent Eviction Planning
   - `ensemble`: List of strategy tuples to try (selects best result)

### Testing Modes

1. **Normal mode** (`data_mode="normal"`):
   - Random maps with controlled density
   - Format: `{map_length}length_{num_agents}agents_{density}density.pth`

2. **MovingAI mode** (`data_mode="movingai"`):
   - Structured maps from MovingAI benchmark
   - Format: `{map_name}_{num_agents}agents.pth`

### Important Parameters

- `max_episode_length`: 256 for 40x40 maps, 386 for 80x80 maps, 512 for warehouse maps
- `test_timeout`: 300 seconds per test case
- Ensemble configurations combine different inference strategies (see `configs/eph.py` for examples)

## File Organization

- `train.py`, `test.py`, `validate.py`: Entry points
- `src/config.py`: Config loader (imports from configs/)
- `src/environment.py`: MAPF environment
- `src/models/`: Neural network architectures
- `src/worker.py`: Ray actors for distributed training
- `src/buffer.py`: Experience replay buffer
- `src/od_mstar3/`: M* pathfinding implementation
- `src/utils/`: Utilities (plotting, video generation)
- `configs/`: Configuration files
- `saved_models/`: Trained model checkpoints
- `test_set/`, `valid_set/`: Evaluation datasets

## Notes

- The project uses `torch.manual_seed(0)` for reproducibility in training
- Test seed controlled by `config.test_seed` (default: 0)
- Models are loaded via Hydra's `instantiate` with `_partial_=True`
- Device for validation configurable via `config.val_device`
- Ray is initialized in training; use `ray.shutdown()` for cleanup
