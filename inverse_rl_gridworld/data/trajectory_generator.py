"""
Trajectory Generator for Expert Demonstrations (3D Version)
Supports 3D GridWorld with 6-direction movement.
"""

import numpy as np
from typing import List, Tuple, Dict, Optional, Callable

from environment.gridworld_env import GridWorldEnv, Action


class Trajectory:
    """A trajectory in 3D gridworld."""

    def __init__(self):
        self.states = []      # List[(x,y,z)]
        self.actions = []     # List[Action or None]
        self.rewards = []     # List[float]
        self.features = []    # List[np.ndarray]

    def add_step(self, state, action, reward, features):
        self.states.append(state)
        self.actions.append(action)
        self.rewards.append(reward)
        self.features.append(features)

    def length(self):
        return len(self.states)

    def get_total_reward(self):
        return sum(self.rewards)

    def get_state_action_pairs(self):
        """
        Return list of (state, action) pairs for IRL.
        The last state has no action, so skip it.
        """
        pairs = []
        for i in range(len(self.states) - 1):
            pairs.append((self.states[i], self.actions[i]))
        return pairs

    def __repr__(self):
        return f"Trajectory(length={self.length()}, total_reward={self.get_total_reward():.2f})"


class TrajectoryGenerator:
    """Generates trajectories in 3D GridWorld."""

    def __init__(self,
                 env: GridWorldEnv,
                 policy: Optional[Callable] = None,
                 max_steps: int = 100):

        self.env = env
        self.max_steps = max_steps

        if policy is None:
            self.policy = self._random_policy
        else:
            self.policy = policy

    # -------------------------------
    # 3D Random Policy
    # -------------------------------
    def _random_policy(self, state):
        """Uniform random over 6 actions."""
        n = len(Action)
        return {action: 1.0 / n for action in Action}

    # -------------------------------
    # Generate a single trajectory
    # -------------------------------
    def generate_trajectory(self,
                            start_state=None,
                            deterministic=False):

        if start_state is None:
            state = self.env.reset()
        else:
            self.env.current_state = start_state
            state = start_state

        traj = Trajectory()
        done = False
        steps = 0

        while not done and steps < self.max_steps:

            action_probs = self.policy(state)
            actions = list(action_probs.keys())
            probs = np.array(list(action_probs.values()), dtype=float)

            # 修复概率不合法情况
            if probs.sum() <= 0 or np.isnan(probs).any():
                probs = np.ones(len(actions)) / len(actions)
            else:
                probs = probs / probs.sum()

            if deterministic:
                action = actions[np.argmax(probs)]
            else:
                action = np.random.choice(actions, p=probs)

            next_state, reward, done, info = self.env.step(action)
            features = self.env.get_state_features(state)

            traj.add_step(state, action, reward, features)

            state = next_state
            steps += 1

        # Add final state features (no action)
        features = self.env.get_state_features(state)
        traj.add_step(state, None, 0.0, features)

        return traj

    # -------------------------------
    # Generate multiple trajectories
    # -------------------------------
    def generate_trajectories(self,
                              n_trajectories,
                              start_state=None,
                              deterministic=False):

        return [
            self.generate_trajectory(start_state, deterministic)
            for _ in range(n_trajectories)
        ]

    # -------------------------------
    # Expert Trajectories (3D)
    # -------------------------------
    def generate_expert_trajectories(self,
                                     n_trajectories,
                                     expert_reward,
                                     temperature=1.0,
                                     discount=0.9):

        policy = self._compute_optimal_policy(expert_reward,
                                              discount,
                                              temperature)

        expert_gen = TrajectoryGenerator(self.env, policy, self.max_steps)
        return expert_gen.generate_trajectories(n_trajectories)

    # -------------------------------
    # 3D Value Iteration
    # -------------------------------
    def _compute_optimal_policy(self,
                                reward_grid,
                                discount,
                                temperature=1.0):

        X, Y, Z = self.env.grid_size
        values = np.zeros((X, Y, Z))
        policy = np.zeros((X, Y, Z, len(Action)))

        for _ in range(80):
            delta = 0

            for x in range(X):
                for y in range(Y):
                    for z in range(Z):

                        state = (x, y, z)

                        if self.env._is_obstacle(state) or self.env._is_terminal(state):
                            continue

                        q_values = []

                        for action in Action:
                            q = 0.0

                            # 3D transition probability
                            for nx in range(X):
                                for ny in range(Y):
                                    for nz in range(Z):
                                        next_state = (nx, ny, nz)
                                        prob = self.env.get_transition_probability(state, action, next_state)
                                        if prob > 0:
                                            reward = reward_grid[nx, ny, nz]
                                            q += prob * (reward + discount * values[nx, ny, nz])

                            q_values.append(q)

                        q_values = np.array(q_values)

                        if temperature > 0:
                            exp_q = np.exp(q_values / temperature)
                            action_probs = exp_q / exp_q.sum()
                        else:
                            action_probs = np.zeros(len(Action))
                            action_probs[np.argmax(q_values)] = 1.0

                        policy[x, y, z] = action_probs

                        new_value = np.dot(q_values, action_probs)
                        delta = max(delta, abs(new_value - values[x, y, z]))
                        values[x, y, z] = new_value

            if delta < 1e-4:
                break

        def policy_func(state):
            x, y, z = state
            return {action: policy[x, y, z, i] for i, action in enumerate(Action)}

        return policy_func


# -------------------------------
# Feature Expectations (3D)
# -------------------------------
def compute_feature_expectations(trajectories, discount=0.9):

    if not trajectories:
        return np.array([])

    feature_dim = trajectories[0].features[0].shape[0]
    fe = np.zeros(feature_dim)

    for traj in trajectories:
        gamma = 1.0
        for f in traj.features:
            fe += gamma * f
            gamma *= discount

    fe /= len(trajectories)
    return fe
