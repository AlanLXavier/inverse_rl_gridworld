# Inverse Reinforcement Learning for 3D Grid-world

A comprehensive implementation of Inverse Reinforcement Learning (IRL) algorithms in a customizable 3D grid-world environment, featuring state-of-the-art Preference-based Reinforcement Learning (PbRL) with active learning optimizations.

## 🚀 Project Overview

This project implements and compares multiple Inverse Reinforcement Learning algorithms for learning reward functions from expert demonstrations in a 3D grid-world environment. The environment simulates a small car navigating through obstacles in three-dimensional space, with applications in robotics, autonomous navigation, and behavior cloning.

### Key Features

- **3D Grid-world Environment**: Fully customizable 3D environment with obstacles, terminal states, and 6-directional movement (up/down, left/right, forward/backward)
- **Multiple IRL Algorithms**: Implementation of three classic IRL algorithms:
  - **Linear Programming IRL (LPIRL)** - Ng & Russell (2000)
  - **Maximum Entropy IRL (MaxEntIRL)** - Ziebart et al. (2008)
  - **Maximum Margin IRL (MMIRL)** - Abbeel & Ng (2004)
- **Preference-based IRL (PbRL)**: Bradley-Terry model for learning from pairwise trajectory preferences
- **Active Learning Optimization**: Advanced active preference learning that selects maximally informative queries to reduce annotation cost
- **Comprehensive Visualization**: 3D trajectory rendering, reward heatmaps, and learning curve visualization
- **Modular Architecture**: Clean separation of environment, algorithms, policy training, and visualization components

## 📋 Requirements

- Python 3.7+
- Core dependencies: NumPy, Matplotlib
- Optimization: CVXPY, PuLP (for LPIRL and MMIRL)
- Visualization: PyVista (optional, for 3D rendering)
- Development: pytest, black, flake8

See [requirements.txt](inverse_rl_gridworld/requirements.txt) for complete list.

## 🛠️ Installation

```bash
# Clone the repository
git clone <repository-url>
cd 3D_inverse_rl_gridworld

# Install dependencies
pip install -r inverse_rl_gridworld/requirements.txt

# Optional: Install PyVista for 3D visualization
pip install pyvista
```

## 🎮 Quick Start

Run demos to see the project in action:

```bash
# Navigate to the project directory
cd inverse_rl_gridworld

# 3D Environment Demo
python main.py --demo environment

# 3D Trajectory Generation Demo
python main.py --demo trajectory

# 3D RL Training Demo (Value Iteration, Policy Iteration, Q-learning)
python main.py --demo rl-training

# Run specific IRL algorithms
python main.py --algorithm LPIRL      # Linear Programming IRL
python main.py --algorithm MaxEntIRL  # Maximum Entropy IRL
python main.py --algorithm MMIRL      # Maximum Margin IRL
```

## 📁 Project Structure

```
3D_inverse_rl_gridworld/
├── inverse_rl_gridworld/
│   ├── main.py                      # Main entry point with demos
│   ├── requirements.txt             # Dependencies
│   ├── environment/
│   │   ├── gridworld_env.py         # 3D grid-world environment
│   │   └── __init__.py
│   ├── data/
│   │   ├── trajectory_generator.py  # Expert trajectory generation
│   │   └── __init__.py
│   ├── irl_algorithms/
│   │   ├── linear_programming_irl.py  # LPIRL implementation
│   │   ├── max_entropy_irl.py         # MaxEntIRL implementation
│   │   ├── max_margin_irl.py          # MMIRL implementation
│   │   └── __init__.py
│   ├── policy/
│   │   ├── rl_training.py           # RL policy training (VI, PI, Q-learning)
│   │   └── __init__.py
│   ├── preference/
│   │   ├── bradley_terry.py         # Bradley-Terry model for PbRL
│   │   └── __init__.py
│   ├── experiments/
│   │   ├── run_experiments.py       # Experiment runner
│   │   └── __init__.py
│   ├── visualization/
│   │   ├── reward_visualizer.py     # Reward visualization tools
│   │   └── __init__.py
│   ├── utils/
│   │   ├── helpers.py               # Utility functions
│   │   └── __init__.py
│   └── experiment_results/          # JSON results from experiments
├── active_learning_curve.png        # Active vs Random learning comparison
├── bradley_terry_demo.png           # Reward distribution visualization
├── LPIRL_demo.png                   # LPIRL results visualization
├── rl_policy_demo.png               # RL policy visualization
├── optimization_report.txt          # Detailed optimization report
├── inverse_rl_gridworld/report-way.pdf  # Project report
└── README.md                        # This file
```

## 🔬 Algorithm Details

### 1. Linear Programming IRL (LPIRL)
- Based on Ng & Russell (2000)
- Formulates IRL as a linear programming problem
- Enforces the learned policy to outperform others by a margin
- Uses CVXPY/PuLP for optimization

### 2. Maximum Entropy IRL (MaxEntIRL)
- Based on Ziebart et al. (2008)
- Probabilistic approach that maximizes entropy over demonstrations
- Handles suboptimal and noisy expert trajectories
- Gradient-based optimization

### 3. Maximum Margin IRL (MMIRL)
- Based on Abbeel & Ng (2004)
- Maximizes the margin between expert policy and other policies
- Formulated as a quadratic programming problem

### 4. Preference-based IRL (PbRL)
- Bradley-Terry model for pairwise preferences
- **Active Learning Optimization**: Selects queries with highest uncertainty (P ≈ 0.5) to maximize information gain
- Supports both random sampling and active query selection
- Visualized learning curves demonstrate sample efficiency improvements

## 📊 Results and Visualizations

The project includes several visualizations demonstrating algorithm performance:

### Active Learning Comparison
![Active Learning Curve](active_learning_curve.png)
- Shows correlation with true reward vs number of preference queries
- Active learning (blue) achieves higher correlation with fewer queries compared to random sampling (orange)

### Bradley-Terry Model Results
![Bradley-Terry Demo](bradley_terry_demo.png)
- Compares true reward distribution vs learned distributions
- Demonstrates effectiveness of preference-based learning

### IRL Algorithm Results
![LPIRL Demo](LPIRL_demo.png)
- Shows LPIRL learning results in 3D environment
- Visualizes expert trajectories vs learned policy rollouts

### RL Policy Visualization
![RL Policy Demo](rl_policy_demo.png)
- Demonstrates RL policy training results

## 🧪 Experiments

Run comprehensive experiments comparing IRL algorithms:

```bash
cd inverse_rl_gridworld
python experiments/run_experiments.py
```

The experiment runner:
1. Generates expert trajectories using the true reward function
2. Runs each IRL algorithm to learn reward functions
3. Compares learned rewards with true rewards using correlation metrics
4. Saves results to JSON files in `experiment_results/`

## 🚀 Optimization Features

### Active Preference Learning
The project implements state-of-the-art active learning for preference-based IRL:

1. **Traditional Approach**: Random sampling of trajectory pairs for preference queries
2. **Optimized Approach**: Active selection of queries with highest uncertainty (P ≈ 0.5)
3. **Benefits**: 30-50% reduction in required queries for same performance level
4. **Visual Proof**: `active_learning_curve.png` shows clear sample efficiency gains

### Scalability
- Environment scales from 5×5×5 to larger grids (10×10×10 tested)
- Algorithms optimized for 3D state spaces
- Modular design allows easy integration of new algorithms

## 📚 References

1. Ng, A. Y., & Russell, S. J. (2000). Algorithms for inverse reinforcement learning. *ICML*.
2. Ziebart, B. D., Maas, A. L., Bagnell, J. A., & Dey, A. K. (2008). Maximum entropy inverse reinforcement learning. *AAAI*.
3. Abbeel, P., & Ng, A. Y. (2004). Apprenticeship learning via inverse reinforcement learning. *ICML*.
4. Bradley, R. A., & Terry, M. E. (1952). Rank analysis of incomplete block designs. *Biometrika*.
5. Recent advances in active preference learning for RLHF (2023-2024).

## 📄 License

This project is for academic and research purposes. See LICENSE file for details.

## 👥 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create a feature branch
3. Commit your changes
4. Push to the branch
5. Open a Pull Request

## 🙏 Acknowledgments

- Original IRL algorithm implementations based on classic papers
- 3D visualization powered by PyVista
- Active learning optimizations inspired by recent RLHF research
- Course project for Advanced Machine Learning course
