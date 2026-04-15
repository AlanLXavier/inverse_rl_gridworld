"""
Maximum Entropy Inverse Reinforcement Learning (MaxEnt IRL)
3D version (full 125-dimensional one-hot features)
Compatible with 3D GridWorldEnv and TrajectoryGenerator
"""

import numpy as np
from typing import List, Dict, Tuple, Optional
from environment.gridworld_env import GridWorldEnv, Action
from data.trajectory_generator import Trajectory, compute_feature_expectations


class MaxEntIRL:
    def __init__(self,
                 env: GridWorldEnv,
                 discount: float = 0.9,
                 learning_rate: float = 0.1,
                 n_iterations: int = 80,
                 regularization: float = 0.01,
                 temperature: float = 1.0):

        self.env = env
        self.discount = discount
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.regularization = regularization
        self.temperature = temperature

        # ---------------------------------------------------------
        # FULL 125 STATES (including obstacles)
        # ---------------------------------------------------------
        X, Y, Z = env.grid_size
        self.n_states = X * Y * Z

        # All states (0..124)
        self.states = [(x, y, z) for x in range(X) for y in range(Y) for z in range(Z)]
        self.state_to_idx = {s: i for i, s in enumerate(self.states)}
        self.idx_to_state = {i: s for s, i in self.state_to_idx.items()}

        # One-hot features (125×125)
        self.feature_matrix = np.eye(self.n_states)

        # Reward weights (125)
        self.reward_weights = np.zeros(self.n_states)

        # Precompute transitions
        self._precompute_transitions()

    # ---------------------------------------------------------
    # Transition model (125×6×125)
    # ---------------------------------------------------------
    def _precompute_transitions(self):
        nA = len(Action)
        self.P = np.zeros((self.n_states, nA, self.n_states))

        for i, s in enumerate(self.states):
            for a_idx, a in enumerate(Action):
                for j, s2 in enumerate(self.states):
                    self.P[i, a_idx, j] = self.env.get_transition_probability(s, a, s2)

    # ---------------------------------------------------------
    # Reward function
    # ---------------------------------------------------------
    def _reward(self, idx):
        state = self.idx_to_state[idx]
        if state in self.env.obstacles:
            return -1e6  # obstacle penalty
        return self.reward_weights[idx]

    # ---------------------------------------------------------
    # Soft value iteration (log-sum-exp)
    # ---------------------------------------------------------
    def _soft_value_iteration(self, reward_weights):
        nA = len(Action)
        V = np.zeros(self.n_states)

        for _ in range(100):
            V_old = V.copy()

            for i in range(self.n_states):
                q = np.zeros(nA)
                for a in range(nA):
                    q[a] = self._reward(i) + self.discount * np.dot(self.P[i, a], V_old)

                m = np.max(q / self.temperature)
                V[i] = m + np.log(np.sum(np.exp((q / self.temperature) - m)))

            if np.max(np.abs(V - V_old)) < 1e-6:
                break

        return V

    # ---------------------------------------------------------
    # Expected state visitation (Monte Carlo)
    # ---------------------------------------------------------
    def _compute_state_visitation(self, reward_weights, initial_probs):
        nA = len(Action)
        V = self._soft_value_iteration(reward_weights)

        visitation = np.zeros(self.n_states)
        n_samples = 800
        max_steps = 40

        for _ in range(n_samples):
            s_idx = np.random.choice(self.n_states, p=initial_probs)
            self.env.current_state = self.idx_to_state[s_idx]

            for _ in range(max_steps):
                visitation[s_idx] += 1

                q = np.zeros(nA)
                for a in range(nA):
                    q[a] = self._reward(s_idx) + self.discount * np.dot(self.P[s_idx, a], V)

                exp_q = np.exp((q / self.temperature) - np.max(q / self.temperature))
                probs = exp_q / exp_q.sum()

                a_idx = np.random.choice(nA, p=probs)
                action = list(Action)[a_idx]

                next_state, _, done, _ = self.env.step(action)
                s_idx = self.state_to_idx[next_state]

                if done:
                    break

        visitation /= visitation.sum()
        return visitation

    # ---------------------------------------------------------
    # Expected feature counts
    # ---------------------------------------------------------
    def _expected_features(self, reward_weights, initial_probs):
        D = self._compute_state_visitation(reward_weights, initial_probs)
        return D @ self.feature_matrix

    # ---------------------------------------------------------
    # Main optimization
    # ---------------------------------------------------------
    def fit(self, trajectories: List[Trajectory]):
        expert_features = compute_feature_expectations(trajectories, self.discount)

        # Initial state distribution
        initial_probs = np.zeros(self.n_states)
        for traj in trajectories:
            s0 = traj.states[0]
            initial_probs[self.state_to_idx[s0]] += 1
        initial_probs /= initial_probs.sum()

        for it in range(self.n_iterations):
            expected_features = self._expected_features(self.reward_weights, initial_probs)

            grad = expert_features - expected_features - self.regularization * self.reward_weights
            self.reward_weights += self.learning_rate * grad

            if it % 10 == 0:
                loss = np.linalg.norm(expert_features - expected_features)
                print(f"Iteration {it}: loss={loss:.4f}")

        return self.reward_weights

    # ---------------------------------------------------------
    # Convert to grid
    # ---------------------------------------------------------
    def learn_reward_from_trajectories(self, trajectories, return_policy=False):
        weights = self.fit(trajectories)

        reward_grid = np.zeros(self.env.grid_size)
        for s, idx in self.state_to_idx.items():
            reward_grid[s] = weights[idx]

        if not return_policy:
            return reward_grid

        policy = self._compute_policy(weights)
        return reward_grid, policy

    # ---------------------------------------------------------
    # Soft-optimal policy
    # ---------------------------------------------------------
    def _compute_policy(self, reward_weights):
        nA = len(Action)
        V = self._soft_value_iteration(reward_weights)

        policy = {}
        for i, state in enumerate(self.states):
            q = np.zeros(nA)
            for a in range(nA):
                q[a] = self._reward(i) + self.discount * np.dot(self.P[i, a], V)

            exp_q = np.exp((q / self.temperature) - np.max(q / self.temperature))
            probs = exp_q / exp_q.sum()

            policy[state] = {a: probs[a_idx] for a_idx, a in enumerate(Action)}

        return policy
