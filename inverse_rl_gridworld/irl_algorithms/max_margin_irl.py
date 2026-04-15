"""
Maximum Margin Inverse Reinforcement Learning (MMIRL)
3D version (full 125-dimensional one-hot features)
Based on Abbeel & Ng (2004)
"""

import numpy as np
from typing import List, Dict, Tuple, Optional
import warnings

try:
    import cvxpy as cp
    CVXPY_AVAILABLE = True
except ImportError:
    CVXPY_AVAILABLE = False
    warnings.warn("cvxpy not available. MMIRL will use subgradient fallback.")

from environment.gridworld_env import GridWorldEnv, Action
from data.trajectory_generator import Trajectory, compute_feature_expectations


class MaxMarginIRL:
    def __init__(self,
                 env: GridWorldEnv,
                 discount: float = 0.9,
                 R_max: float = 1.0,
                 epsilon: float = 0.01,
                 n_iterations: int = 20):

        self.env = env
        self.discount = discount
        self.R_max = R_max
        self.epsilon = epsilon
        self.n_iterations = n_iterations

        # ---------------------------------------------------------
        # FULL 125 STATES (including obstacles)
        # ---------------------------------------------------------
        X, Y, Z = env.grid_size
        self.n_states = X * Y * Z

        self.states = [(x, y, z) for x in range(X) for y in range(Y) for z in range(Z)]
        self.state_to_idx = {s: i for i, s in enumerate(self.states)}
        self.idx_to_state = {i: s for s, i in self.state_to_idx.items()}

        # One-hot features (125×125)
        self.feature_matrix = np.eye(self.n_states)

        # Reward weights (125)
        self.reward_weights = np.zeros(self.n_states)

        # Precompute transitions
        self._precompute_transitions()

        # Policy set
        self.policies = []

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
            return -1e6
        return self.reward_weights[idx]

    # ---------------------------------------------------------
    # Compute feature expectations of a policy
    # ---------------------------------------------------------
    def _compute_policy_feature_expectations(self, policy):
        nA = len(Action)

        # Uniform initial distribution
        p0 = np.ones(self.n_states) / self.n_states

        # Transition under policy
        P_pi = np.zeros((self.n_states, self.n_states))
        for i in range(self.n_states):
            for a in range(nA):
                P_pi[i] += policy[i, a] * self.P[i, a]

        # Solve stationary distribution
        A = np.eye(self.n_states) - self.discount * P_pi.T
        b = (1 - self.discount) * p0
        mu = np.linalg.solve(A, b)

        return mu @ self.feature_matrix

    # ---------------------------------------------------------
    # Optimal policy for given reward
    # ---------------------------------------------------------
    def _compute_optimal_policy(self, reward):
        nA = len(Action)
        V = np.zeros(self.n_states)

        # Value iteration
        for _ in range(100):
            V_old = V.copy()
            for i in range(self.n_states):
                q = np.zeros(nA)
                for a in range(nA):
                    q[a] = reward[i] + self.discount * np.dot(self.P[i, a], V_old)
                V[i] = np.max(q)
            if np.max(np.abs(V - V_old)) < 1e-6:
                break

        # Deterministic policy
        policy = np.zeros((self.n_states, nA))
        for i in range(self.n_states):
            q = np.zeros(nA)
            for a in range(nA):
                q[a] = reward[i] + self.discount * np.dot(self.P[i, a], V)
            policy[i, np.argmax(q)] = 1.0

        return policy

    # ---------------------------------------------------------
    # Quadratic program for reward weights
    # ---------------------------------------------------------
    def _solve_qp(self, expert_exp, policies):
        if not CVXPY_AVAILABLE:
            raise RuntimeError("cvxpy not available")

        nF = len(expert_exp)
        w = cp.Variable(nF)

        constraints = [cp.norm(w, "inf") <= self.R_max]

        for policy in policies:
            pi_exp = self._compute_policy_feature_expectations(policy)
            constraints.append(cp.sum(cp.multiply(w, expert_exp - pi_exp)) >= 1.0)

        objective = cp.Minimize(cp.norm(w, 2))
        prob = cp.Problem(objective, constraints)
        prob.solve()

        if w.value is None:
            raise RuntimeError("QP failed")

        return w.value

    # ---------------------------------------------------------
    # Subgradient fallback
    # ---------------------------------------------------------
    def _solve_subgradient(self, expert_exp, policies):
        w = np.zeros_like(expert_exp)
        lr = 0.1

        for _ in range(100):
            margins = []
            exps = []

            for policy in policies:
                pi_exp = self._compute_policy_feature_expectations(policy)
                margins.append(np.dot(w, expert_exp - pi_exp))
                exps.append(pi_exp)

            worst = np.argmin(margins)
            if margins[worst] >= 1.0:
                grad = w
            else:
                grad = expert_exp - exps[worst]

            w -= lr * grad
            lr *= 0.99

            if np.linalg.norm(w, np.inf) > self.R_max:
                w = w * (self.R_max / np.linalg.norm(w, np.inf))

        return w

    # ---------------------------------------------------------
    # Main MMIRL loop
    # ---------------------------------------------------------
    def fit(self, trajectories):
        expert_exp = compute_feature_expectations(trajectories, self.discount)

        # Start with random policy
        nA = len(Action)
        random_policy = np.ones((self.n_states, nA)) / nA
        self.policies = [random_policy]

        for it in range(self.n_iterations):
            print(f"MMIRL iteration {it+1}/{self.n_iterations}")

            try:
                w = self._solve_qp(expert_exp, self.policies)
            except Exception:
                w = self._solve_subgradient(expert_exp, self.policies)

            self.reward_weights = w
            reward = w.copy()

            new_policy = self._compute_optimal_policy(reward)

            # Check if new policy already exists
            if any(np.allclose(p, new_policy) for p in self.policies):
                print("Converged: policy repeated.")
                break

            self.policies.append(new_policy)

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

        policy = self._compute_optimal_policy(weights)
        policy_grid = {}
        for s, idx in self.state_to_idx.items():
            policy_grid[s] = {a: policy[idx, a.value] for a in Action}

        return reward_grid, policy_grid
