#!/usr/bin/env python3
"""
Main entry point for Inverse Reinforcement Learning for 3D Grid-world
"""

import argparse
import sys
import os
import numpy as np

# Add project directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from environment.gridworld_env import create_default_3d_gridworld, Action
from data.trajectory_generator import Trajectory


# ============================================================
# Utility: rollout a policy into a trajectory
# ============================================================
def rollout_policy(env, policy, max_steps=40):
    traj = Trajectory()
    state = env.start_state
    env.current_state = state

    for _ in range(max_steps):
        # pick best action
        action = max(policy[state], key=policy[state].get)
        next_state, reward, done, _ = env.step(action)

        traj.add_step(state, action, reward, env.get_state_features(state))
        state = next_state

        if done:
            break

    return traj


# ============================================================
# 3D Environment Demo
# ============================================================
def run_environment_demo():
    from environment.gridworld_env import create_default_3d_gridworld

    print("="*80)
    print("3D GridWorld Environment Demo - Small Car Obstacle Avoidance")
    print("="*80)

    env = create_default_3d_gridworld()
    print(f"Environment created: {env.grid_size} grid (x, y, z)")
    print(f"Number of obstacles: {len(env.obstacles)}")
    print(f"Terminal states: {env.terminal_states}")
    print(f"Start state: {env.start_state}")

    print("\nInitial state (3D render):")
    env.render_3d()

    print("\nTaking 12 random steps in 3D space...")
    env.reset()
    for i in range(12):
        action = np.random.choice(list(Action))
        next_state, reward, done, info = env.step(action)
        print(f"Step {i+1:2d}: Action={action.name:8} → State={next_state}, "
              f"Reward={reward:.3f}, Done={done}")
        if done:
            print("Reached goal!")
            break

    print("\nFinal state (3D render):")
    env.render_3d()


# ============================================================
# 3D Trajectory Demo
# ============================================================
def run_trajectory_demo():
    from environment.gridworld_env import create_default_3d_gridworld
    from data.trajectory_generator import TrajectoryGenerator

    print("="*80)
    print("3D Trajectory Generation Demo")
    print("="*80)

    env = create_default_3d_gridworld()
    generator = TrajectoryGenerator(env, max_steps=60)

    trajectories = generator.generate_trajectories(3)
    print(f"Generated {len(trajectories)} 3D trajectories.")

    for i, traj in enumerate(trajectories):
        print(f"Trajectory {i+1}: length = {traj.length()} steps, total reward = {traj.get_total_reward():.3f}")

    print("\nRendering first trajectory in 3D...")
    env.render_trajectory_3d(trajectories[0])


# ============================================================
# 3D RL Training Demo
# ============================================================
def run_rl_training_demo():
    from environment.gridworld_env import create_default_3d_gridworld
    from policy.rl_training import RLPolicyTrainer

    print("="*80)
    print("3D RL Training Demo (Value Iteration / Policy Iteration / Q-learning)")
    print("="*80)

    env = create_default_3d_gridworld()
    trainer = RLPolicyTrainer(env)

    print("\nRunning Value Iteration...")
    reward_grid = env.reward_grid
    trainer.value_iteration(reward_grid)
    print("Value Iteration complete.")

    print("\nRunning Policy Iteration...")
    trainer.policy_iteration(reward_grid)
    print("Policy Iteration complete.")

    print("\nRunning Q-learning...")
    trainer.q_learning(reward_grid)
    print("Q-learning complete.")

    print("\nRL Training Demo Finished.")


# ============================================================
# 3D LPIRL Demo
# ============================================================
def run_lpir_demo():
    from environment.gridworld_env import create_default_3d_gridworld
    from data.trajectory_generator import TrajectoryGenerator
    from irl_algorithms.linear_programming_irl import LinearProgrammingIRL

    print("="*80)
    print("3D Linear Programming IRL (Ng & Russell 2000)")
    print("="*80)

    env = create_default_3d_gridworld()
    generator = TrajectoryGenerator(env, max_steps=60)

    expert_reward = np.zeros(env.grid_size)
    goal = (4, 4, 4)
    expert_reward[goal] = 1.0

    print("\nGenerating expert trajectories...")
    expert_trajs = generator.generate_expert_trajectories(
        n_trajectories=10,
        expert_reward=expert_reward,
        temperature=0.3,
        discount=0.9
    )
    print(f"Generated {len(expert_trajs)} expert trajectories.")

    print("\nRendering expert trajectory in 3D...")
    env.render_trajectory_3d(expert_trajs[0])

    print("\nRunning LPIRL...")
    irl = LinearProgrammingIRL(env, discount=0.9, R_max=1.0, eps=0.01)
    learned_reward, learned_policy = irl.learn_reward_from_trajectories(
        expert_trajs, return_policy=True
    )

    print("\nRendering learned policy rollout in 3D...")
    rollout = rollout_policy(env, learned_policy)
    env.render_trajectory_3d(rollout)

    print("\nLPIRL Demo Finished.")


# ============================================================
# 3D MaxEnt IRL Demo
# ============================================================
def run_maxent_demo():
    from environment.gridworld_env import create_default_3d_gridworld
    from data.trajectory_generator import TrajectoryGenerator
    from irl_algorithms.max_entropy_irl import MaxEntIRL

    print("="*80)
    print("3D Maximum Entropy IRL (Ziebart 2008)")
    print("="*80)

    env = create_default_3d_gridworld()
    generator = TrajectoryGenerator(env, max_steps=60)

    expert_reward = np.zeros(env.grid_size)
    goal = (4, 4, 4)
    expert_reward[goal] = 1.0

    print("\nGenerating expert trajectories...")
    expert_trajs = generator.generate_expert_trajectories(
        n_trajectories=20,
        expert_reward=expert_reward,
        temperature=0.5,
        discount=0.9
    )
    print(f"Generated {len(expert_trajs)} expert trajectories.")

    print("\nRendering expert trajectory in 3D...")
    env.render_trajectory_3d(expert_trajs[0])

    print("\nRunning MaxEnt IRL...")
    irl = MaxEntIRL(
        env,
        discount=0.9,
        learning_rate=0.1,
        n_iterations=60,
        regularization=0.01,
        temperature=1.0
    )

    learned_reward, learned_policy = irl.learn_reward_from_trajectories(
        expert_trajs, return_policy=True
    )

    print("\nRendering learned policy rollout in 3D...")
    rollout = rollout_policy(env, learned_policy)
    env.render_trajectory_3d(rollout)

    print("\nMaxEnt IRL Demo Finished.")


# ============================================================
# 3D MMIRL Demo
# ============================================================
def run_mmir_demo():
    from environment.gridworld_env import create_default_3d_gridworld
    from data.trajectory_generator import TrajectoryGenerator
    from irl_algorithms.max_margin_irl import MaxMarginIRL

    print("="*80)
    print("3D Maximum Margin IRL (Abbeel & Ng 2004)")
    print("="*80)

    env = create_default_3d_gridworld()
    generator = TrajectoryGenerator(env, max_steps=60)

    expert_reward = np.zeros(env.grid_size)
    goal = (4, 4, 4)
    expert_reward[goal] = 1.0

    print("\nGenerating expert trajectories...")
    expert_trajs = generator.generate_expert_trajectories(
        n_trajectories=15,
        expert_reward=expert_reward,
        temperature=0.4,
        discount=0.9
    )
    print(f"Generated {len(expert_trajs)} expert trajectories.")

    print("\nRendering expert trajectory in 3D...")
    env.render_trajectory_3d(expert_trajs[0])

    print("\nRunning MMIRL...")
    irl = MaxMarginIRL(
        env,
        discount=0.9,
        R_max=1.0,
        epsilon=0.01,
        n_iterations=15
    )

    learned_reward, learned_policy = irl.learn_reward_from_trajectories(
        expert_trajs, return_policy=True
    )

    print("\nRendering learned policy rollout in 3D...")
    rollout = rollout_policy(env, learned_policy)
    env.render_trajectory_3d(rollout)

    print("\nMMIRL Demo Finished.")


# ============================================================
# Component List
# ============================================================
def list_components():
    print("="*80)
    print("Inverse Reinforcement Learning for 3D Grid-world")
    print("Available Components:")
    print("="*80)
    print("Environment           gridworld_env.py")
    print("Trajectory Generator  trajectory_generator.py")
    print("RL Training           policy/rl_training.py")
    print("IRL Algorithms        LPIRL (3D) / MaxEntIRL (3D) / MMIRL (3D)")
    print("\nUsage examples:")
    print("  python main.py --demo environment")
    print("  python main.py --demo trajectory")
    print("  python main.py --demo rl-training")
    print("  python main.py --algorithm LPIRL")
    print("  python main.py --algorithm MaxEntIRL")
    print("  python main.py --algorithm MMIRL")


# ============================================================
# Main
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="Inverse Reinforcement Learning for 3D Grid-world")
    group = parser.add_mutually_exclusive_group()

    group.add_argument("--demo", type=str,
                       choices=["environment", "trajectory", "rl-training"],
                       help="Run a specific 3D demo")

    group.add_argument("--algorithm", type=str,
                       choices=["LPIRL", "MaxEntIRL", "MMIRL"],
                       help="Run a specific IRL algorithm")

    group.add_argument("--list", action="store_true", help="List available components")

    args = parser.parse_args()

    if args.list:
        list_components()

    elif args.demo == "environment":
        run_environment_demo()

    elif args.demo == "trajectory":
        run_trajectory_demo()

    elif args.demo == "rl-training":
        run_rl_training_demo()

    elif args.algorithm == "LPIRL":
        run_lpir_demo()

    elif args.algorithm == "MaxEntIRL":
        run_maxent_demo()

    elif args.algorithm == "MMIRL":
        run_mmir_demo()

    else:
        parser.print_help()
        print("\nQuick start:")
        print("  python main.py --demo environment")


if __name__ == "__main__":
    try:
        main()
    except ImportError as e:
        print(f"\nImport error: {e}")
        print("Make sure your file paths are correct.")
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
