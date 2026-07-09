# Social Gym: Benchmark of Environments for Social Robotics

[![License](https://img.shields.io/badge/license-BSD%203--Clause-blue.svg)](LICENSE)
[![Python Version](https://img.shields.io/badge/python-3.10-blue.svg)](https://www.python.org/)

`social_gym` is a Python library that provides a benchmark of [Gymnasium](https://gymnasium.farama.org/) environments for reinforcement learning, active learning, and preference-based learning in the context of social robotics. It simulates robot interactions in human-populated environments, gaze control, and 2D track racing scenarios.

---

## 🚀 Installation & Setup

### 📦 Local Environment Setup (Conda)
You can create a conda environment with all dependencies using the provided `environment.yaml` file:

```bash
# Create the Conda environment
conda env create -f environment.yaml

# Activate the environment
conda activate pbl

# Install the social_gym package in editable mode
pip install -e .
```

### 🐳 Singularity/Apptainer Container
For high-performance computing clusters or isolated execution, a Singularity/Apptainer recipe is provided (`container.def`):

```bash
# Build the container
singularity build social_gym.sif container.def

# Run a test script inside the container
singularity exec social_gym.sif python tests/test_social_navigation.py
```

---

## 🏛️ Registered Environments

The environments are registered with Gymnasium under the following IDs. You can inspect their registrations in [`social_gym/__init__.py`](social_gym/__init__.py).

| Environment ID | Class Path | Description |
| :--- | :--- | :--- |
| **`SocialNavigation-v0`** | `social_gym.envs.robotics.social_navigation:SocialNavigationEnv` | Standard social navigation in a simulated room with moving humans. Uses an occupancy map observation space. |
| **`SocialNavigationImprovement-v0`** | `social_gym.envs.robotics.social_navigation:SocialNavigationEnv` | Social navigation environment utilizing a reward based on distance-to-goal improvement. |
| **`SocialNavigationImprovementFullInfo-v0`**| `social_gym.envs.robotics.minimal_mpi_env_no_map:MpiEnvNoMap` | Social navigation environment that returns exact coordinates/states instead of occupancy grids. |
| **`ScenarioSimulation-v0`** | `social_gym.envs.robotics.scenario_simulation:ScenarioSimulationEnv` | Runs structured scenarios with predetermined human trajectories and group formations. |
| **`GazeControl-v0`** | `social_gym.envs.robotics.synthetic:SyntheticEnv` | Simulated gaze control task. Evaluates focal/visual attention, audio signals, and field-of-view movements. |
| **`TwodRacer-v0`** | `social_gym.envs.robotics.rbf_twod_infinite_track_racer:RBFStateTwoDInfiniteTrackRacerContinuousActionEnv` | Continuous action racing game on an infinite 2D track. |
| **`TwodObjectCollection-v0`** | `social_gym.envs.robotics.rbf_twod_object_collection:RBFStateTwoDObjectCollectionContinuousActionEnv` | 2D environment requiring an agent to navigate to collect objects. |

### 🎯 Multi-Task Variants
We also register multi-task equivalents designed for meta-RL and multi-task learning (e.g. `n_tasks=120` by default):
*   `MultiTaskSocialNavigation-v0`
*   `MultiTaskGazeControl-v0`
*   `MultiTaskTwodRacer-v0`

---

## 💻 Usage Example

Here is a quick example of how to initialize and run an episode in the standard `SocialNavigation` environment:

```python
import gymnasium as gym
import social_gym

# Create the environment
env = gym.make('SocialNavigation-v0', render_mode='rgb_array')

# Reset the environment
observation, info = env.reset()

terminated = False
truncated = False

while not (terminated or truncated):
    # Sample a random action (e.g. [forward_velocity, angular_velocity])
    action = env.action_space.sample()
    
    # Step the environment
    observation, reward, terminated, truncated, info = env.step(action)
    
    # Render the environment (if render_mode is set)
    frame = env.render()

env.close()
```

### ⚙️ Custom Configurations
Environments use `exputils.AttrDict` for configurations. You can customize the number of humans, target speeds, and rewards by passing a custom config object:

```python
import exputils as eu
import gymnasium as gym

custom_config = eu.AttrDict(
    n_max_humans=5,
    random_nb_humans=True,
    reward_config=eu.AttrDict(
        social_space_threshold=1.2,
        target_speed=0.85
    )
)

env = gym.make('SocialNavigation-v0', config=custom_config)
```

---

## 📁 Repository Structure

```text
├── social_gym/                # Main package directory
│   ├── envs/                  # Gymnasium environments
│   │   ├── robotics/          # Core environment implementations (Social nav, Gaze control, Racer)
│   │   └── multitasks/        # Multi-task environments
│   ├── lib/                   # Utility components
│   │   ├── occupancy_grid_maker.py
│   │   ├── random_reward_generator.py
│   │   └── poseEstimation/    # Helper libraries for gaze and skeleton rendering
│   └── wrappers/              # Gymnasium wrappers (e.g., HideFeatureWrapper)
├── tests/                     # Interactive testing and scenario validation scripts
├── environment.yaml           # Conda package configuration
├── requirements.txt           # Pip dependencies
├── setup.cfg                  # Metadata and packaging config
└── pyproject.toml             # Build system requirements
```

---

## 🧪 Running Tests & Visualizations

The `tests/` directory contains various scripts to check rendering, human avoidance behaviors, and environment execution. 

To run a visualization of the social navigation agent:
```bash
python tests/test_social_navigation.py
```

*Note: Some test scripts are designed to open interactive matplotlib figures and block on `plt.show()` for visual inspection.*
