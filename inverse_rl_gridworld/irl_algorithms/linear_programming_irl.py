"""
Linear Programming Inverse Reinforcement Learning (LPIRL) for 3D GridWorld
Implementation of Ng & Russell (2000), adapted to 3D GridWorldEnv.
"""

import numpy as np
from typing import List, Tuple, Dict, Any, Optional
import warnings

try:
    import cvxpy as cp
    CVXPY_AVAILABLE = True
except ImportError:
    try:
        import pulp
        CVXPY_AVAILABLE = False
        PULP_AVAILABLE = True
    except ImportError:
        CVXPY_AVAILABLE = False
        PULP_AVAILABLE = False
        warnings.warn("Neither cvxpy nor pulp is available. LPIRL will not work.")

from environment.gridworld_env import GridWorldEnv, Action
from data.trajectory_generator import Trajectory


class LinearProgrammingIRL:
    """
    Linear Programming Inverse Reinforcement Learning (Ng & Russell 2000) in 3D GridWorld.

    Attributes:
        env (GridWorldEnv): 3D grid world environment
        discount (float): Discount factor
        R_max (float): Maximum reward value constraint
        eps (float): Small constant for optimality margin
        solver (str): LP solver to use (for cvxpy)
    """

    def __init__(self,
                 env: GridWorldEnv,
                 discount: float = 0.9,
                 R_max: float = 1.0,
                 eps: float = 0.01,
                 solver: str = "ECOS"):
        self.env = env
        self.discount = discount
        self.R_max = R_max
        self.eps = eps
        self.solver = solver

        # All valid (non-obstacle) 3D states
        self.states = self.env.get_all_states()
        self.n_states = len(self.states)

        # Map states <-> indices
        self.state_to_idx = {s: i for i, s in enumerate(self.states)}

        # Precompute transition probabilities P[s,a,s']
        self._precompute_transitions()

    # ---------------------------------------------------------
    # Transition model
    # ---------------------------------------------------------
    def _precompute_transitions(self) -> None:
        n_states = self.n_states
        n_actions = len(Action)
        self.P = np.zeros((n_states, n_actions, n_states))

        for i, s in enumerate(self.states):
            for a_idx, action in enumerate(Action):
                for j, s_prime in enumerate(self.states):
                    prob = self.env.get_transition_probability(s, action, s_prime)
                    self.P[i, a_idx, j] = prob

    # ---------------------------------------------------------
    # Value & policy for a given reward
    # ---------------------------------------------------------
    def _compute_value_function(self, reward: np.ndarray) -> np.ndarray:
        n_states = self.n_states
        n_actions = len(Action)
        V = np.zeros(n_states)

        for _ in range(100):
            delta = 0.0
            for i in range(n_states):
                q_values = np.zeros(n_actions)
                for a in range(n_actions):
                    q_values[a] = reward[i] + self.discount * np.dot(self.P[i, a], V)
                new_v = np.max(q_values)
                delta = max(delta, abs(new_v - V[i]))
                V[i] = new_v
            if delta < 1e-6:
                break

        return V

    def _compute_optimal_policy(self, reward: np.ndarray) -> np.ndarray:
        n_states = self.n_states
        n_actions = len(Action)

        V = self._compute_value_function(reward)
        Q = np.zeros((n_states, n_actions))

        for i in range(n_states):
            for a in range(n_actions):
                Q[i, a] = reward[i] + self.discount * np.dot(self.P[i, a], V)

        policy = np.zeros((n_states, n_actions))
        policy[np.arange(n_states), np.argmax(Q, axis=1)] = 1.0
        return policy

    # ---------------------------------------------------------
    # Expert policy from trajectories
    # ---------------------------------------------------------
    def _expert_policy_from_trajectories(self, trajectories: List[Trajectory]) -> np.ndarray:
        n_states = self.n_states
        n_actions = len(Action)
        counts = np.zeros((n_states, n_actions))

        for traj in trajectories:
            for state, action in traj.get_state_action_pairs():
                if action is None:
                    continue
                i = self.state_to_idx[state]
                a_idx = action.value
                counts[i, a_idx] += 1

        policy = np.zeros((n_states, n_actions))
        for i in range(n_states):
            total = counts[i].sum()
            if total > 0:
                policy[i] = counts[i] / total
            else:
                policy[i] = 1.0 / n_actions
        return policy

    # ---------------------------------------------------------
    # Main fit
    # ---------------------------------------------------------
    def fit(self, trajectories: List[Trajectory]) -> np.ndarray:
        if not CVXPY_AVAILABLE and not PULP_AVAILABLE:
            raise ImportError("Neither cvxpy nor pulp is installed. Please install cvxpy or pulp.")

        n_states = self.n_states
        n_actions = len(Action)

        expert_policy = self._expert_policy_from_trajectories(trajectories)

        if CVXPY_AVAILABLE:
            return self._fit_cvxpy(expert_policy, n_states, n_actions)
        else:
            return self._fit_pulp(expert_policy, n_states, n_actions)

    # ---------------------------------------------------------
    # CVXPY solver
    # ---------------------------------------------------------
    def _fit_cvxpy(self, expert_policy: np.ndarray, n_states: int, n_actions: int) -> np.ndarray:
        R = cp.Variable(n_states)
        V = cp.Variable(n_states)

        constraints = []
        constraints.append(R >= -self.R_max)
        constraints.append(R <= self.R_max)

        for i in range(n_states):
            for a in range(n_actions):
                expr = R[i] + self.discount * cp.sum(cp.multiply(self.P[i, a], V))
                if expert_policy[i, a] < 0.5:
                    constraints.append(V[i] >= expr + self.eps)
                else:
                    constraints.append(V[i] >= expr)

        constraints.append(cp.sum(R) >= 0.1)
        objective = cp.Minimize(cp.sum(cp.abs(R)))

        problem = cp.Problem(objective, constraints)
        try:
            problem.solve(solver=self.solver)
        except Exception as e:
            warnings.warn(f"CVXPY solver failed with {self.solver}: {e}. Trying default solver.")
            problem.solve()

        if R.value is None:
            raise RuntimeError("LPIRL failed: no reward solution found.")
        return R.value

    # ---------------------------------------------------------
    # PuLP solver
    # ---------------------------------------------------------
    def _fit_pulp(self, expert_policy: np.ndarray, n_states: int, n_actions: int) -> np.ndarray:
        import pulp

        prob = pulp.LpProblem("LPIRL_3D", pulp.LpMinimize)

        R_vars = [pulp.LpVariable(f"R_{i}", lowBound=-self.R_max, upBound=self.R_max)
                  for i in range(n_states)]
        V_vars = [pulp.LpVariable(f"V_{i}") for i in range(n_states)]

        abs_R_vars = [pulp.LpVariable(f"abs_R_{i}", lowBound=0) for i in range(n_states)]
        for i in range(n_states):
            prob += abs_R_vars[i] >= R_vars[i]
            prob += abs_R_vars[i] >= -R_vars[i]
        prob += pulp.lpSum(abs_R_vars)

        for i in range(n_states):
            for a in range(n_actions):
                expected_next_v = pulp.lpSum(self.P[i, a, j] * V_vars[j] for j in range(n_states))
                if expert_policy[i, a] < 0.5:
                    prob += V_vars[i] >= R_vars[i] + self.discount * expected_next_v + self.eps
                else:
                    prob += V_vars[i] >= R_vars[i] + self.discount * expected_next_v

        prob += pulp.lpSum(R_vars) >= 0.1
        prob.solve(pulp.PULP_CBC_CMD(msg=False))

        if pulp.LpStatus[prob.status] != "Optimal":
            raise RuntimeError(f"LPIRL (PuLP) failed with status: {pulp.LpStatus[prob.status]}")

        R = np.array([pulp.value(R_vars[i]) for i in range(n_states)])
        return R

    # ---------------------------------------------------------
    # Convenience API
    # ---------------------------------------------------------
    def learn_reward_from_trajectories(self,
                                       trajectories: List[Trajectory],
                                       return_policy: bool = False):
        R_vec = self.fit(trajectories)

        reward_grid = np.zeros(self.env.grid_size)
        for state, idx in self.state_to_idx.items():
            reward_grid[state] = R_vec[idx]

        if not return_policy:
            return reward_grid

        policy_mat = self._compute_optimal_policy(R_vec)
        policy_grid: Dict[Tuple[int, int, int], Dict[Action, float]] = {}
        for state, idx in self.state_to_idx.items():
            policy_grid[state] = {action: policy_mat[idx, action.value] for action in Action}

        return reward_grid, policy_grid


# ---------------------------------------------------------
# Simple 3D test (optional)
# ---------------------------------------------------------
def test_lpirl_3d():
    """Quick test of 3D LPIRL on default 5x5x5 GridWorld."""
    from environment.gridworld_env import create_default_3d_gridworld
    from data.trajectory_generator import TrajectoryGenerator

    print("Testing 3D Linear Programming IRL")
    print("=" * 60)

    env = create_default_3d_gridworld()
    print(f"Environment: {env.grid_size} grid")
    print(f"Number of states: {len(env.get_all_states())}")

    generator = TrajectoryGenerator(env, max_steps=60)

    expert_reward = np.zeros(env.grid_size)
    goal = (4, 4, 4)
    expert_reward[goal] = 1.0

    expert_trajs = generator.generate_expert_trajectories(
        n_trajectories=10,
        expert_reward=expert_reward,
        temperature=0.3,
        discount=0.9
    )
    print(f"\nGenerated {len(expert_trajs)} expert trajectories")

    irl = LinearProgrammingIRL(env, discount=0.9, R_max=1.0, eps=0.01)

    try:
        learned_reward, learned_policy = irl.learn_reward_from_trajectories(
            expert_trajs, return_policy=True
        )

        print("\nLearned reward summary:")
        print(f"Min: {learned_reward.min():.3f}, Max: {learned_reward.max():.3f}")
        print(f"Mean |R_learned - R_true|: {np.mean(np.abs(learned_reward - expert_reward)):.3f}")

        print(f"\nGoal state {goal}:")
        print(f"True reward:    {expert_reward[goal]:.3f}")
        print(f"Learned reward: {learned_reward[goal]:.3f}")

        start_state = env.start_state
        if start_state in learned_policy:
            print(f"\nLearned policy at start state {start_state}:")
            for action, prob in learned_policy[start_state].items():
                if prob > 0.1:
                    print(f"  {action.name}: {prob:.3f}")

    except ImportError as e:
        print(f"\nSkipping LPIRL test: {e}")
    except Exception as e:
        print(f"\nLPIRL failed: {e}")


if __name__ == "__main__":
    test_lpirl_3d()
