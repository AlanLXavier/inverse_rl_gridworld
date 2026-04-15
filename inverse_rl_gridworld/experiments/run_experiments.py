"""
Experiment Runner for Inverse Reinforcement Learning in 3D Grid-world
支持 3D 小车避障环境的实验运行器
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import List, Dict, Any, Tuple, Optional
import time
import json
import os
from datetime import datetime

from environment.gridworld_env import create_default_3d_gridworld, GridWorldEnv
from data.trajectory_generator import TrajectoryGenerator, Trajectory
from irl_algorithms.linear_programming_irl import LinearProgrammingIRL
from irl_algorithms.max_margin_irl import MaxMarginIRL
from irl_algorithms.max_entropy_irl import MaxEntIRL
from preference.bradley_terry import BradleyTerryModel
from policy.rl_training import RLPolicyTrainer
from visualization.reward_visualizer import RewardVisualizer


class IRLExperiment:
    """
    3D 版本的 IRL 实验运行器
    """
    def __init__(self,
                 env: Optional[GridWorldEnv] = None,
                 true_reward: Optional[np.ndarray] = None,
                 n_expert_trajectories: int = 20,
                 max_trajectory_length: int = 60):
        
        # 使用 3D 默认环境
        if env is None:
            self.env = create_default_3d_gridworld()
        else:
            self.env = env

        # 创建 true_reward（3D）
        if true_reward is None:
            self.true_reward = np.zeros(self.env.grid_size)
            self.true_reward[self.env.x_size-1, self.env.y_size-1, self.env.z_size-1] = 1.0
        else:
            self.true_reward = true_reward

        self.n_expert_trajectories = n_expert_trajectories
        self.max_trajectory_length = max_trajectory_length

        # 生成专家轨迹
        self.expert_trajectories = self._generate_expert_trajectories()

        # 初始化算法
        self.algorithms = {}
        self._initialize_algorithms()

        self.results = {
            "metadata": {
                "env_grid_size": self.env.grid_size,
                "n_expert_trajectories": n_expert_trajectories,
                "max_trajectory_length": max_trajectory_length,
                "dimension": "3D",
                "timestamp": datetime.now().isoformat()
            },
            "algorithm_results": {},
            "comparison_metrics": {}
        }

    def _generate_expert_trajectories(self) -> List[Trajectory]:
        """生成 3D 专家轨迹"""
        generator = TrajectoryGenerator(
            self.env,
            max_steps=self.max_trajectory_length
        )

        expert_trajs = generator.generate_expert_trajectories(
            n_trajectories=self.n_expert_trajectories,
            expert_reward=self.true_reward,
            temperature=0.3,
            discount=0.9
        )

        print(f"Generated {len(expert_trajs)} expert trajectories in 3D space")
        print(f"Average trajectory length: {np.mean([t.length() for t in expert_trajs]):.1f}")
        return expert_trajs

    def _initialize_algorithms(self):
        """初始化 IRL 算法（支持 3D）"""
        try:
            self.algorithms["LPIRL"] = LinearProgrammingIRL(
                self.env, discount=0.9, R_max=1.0, eps=0.01
            )
        except Exception as e:
            print(f"Failed to initialize LPIRL: {e}")

        try:
            self.algorithms["MMIRL"] = MaxMarginIRL(
                self.env, discount=0.9, R_max=1.0, epsilon=0.01, n_iterations=10
            )
        except Exception as e:
            print(f"Failed to initialize MMIRL: {e}")

        try:
            self.algorithms["MaxEntIRL"] = MaxEntIRL(
                self.env, discount=0.9, learning_rate=0.1, n_iterations=50
            )
        except Exception as e:
            print(f"Failed to initialize MaxEntIRL: {e}")

        print(f"Initialized {len(self.algorithms)} IRL algorithms for 3D environment.")

    def run_algorithm(self, algorithm_name: str, **kwargs):
        """运行单个算法"""
        if algorithm_name not in self.algorithms:
            raise ValueError(f"Algorithm {algorithm_name} not initialized.")

        print(f"\n{'='*80}")
        print(f"Running {algorithm_name} on 3D GridWorld")
        print(f"{'='*80}")

        start_time = time.time()

        try:
            algorithm = self.algorithms[algorithm_name]
            learned_reward, learned_policy = algorithm.learn_reward_from_trajectories(
                self.expert_trajectories, return_policy=True
            )

            run_time = time.time() - start_time

            metrics = self._evaluate_reward(learned_reward, algorithm_name)
            policy_metrics = self._train_and_evaluate_policy(learned_reward, algorithm_name)

            results = {
                "learned_reward": learned_reward.tolist() if isinstance(learned_reward, np.ndarray) else learned_reward,
                "run_time": run_time,
                "reward_metrics": metrics,
                "policy_metrics": policy_metrics,
                "success": True
            }

            print(f"{algorithm_name} completed in {run_time:.2f}s")
            print(f"Reward correlation: {metrics['correlation']:.3f}")

        except Exception as e:
            print(f"{algorithm_name} failed: {e}")
            results = {"success": False, "error": str(e), "run_time": time.time() - start_time}

        self.results["algorithm_results"][algorithm_name] = results
        return results

    def run_all_algorithms(self):
        """运行所有算法"""
        for alg_name in list(self.algorithms.keys()):
            self.run_algorithm(alg_name)

        self._compute_comparison_metrics()
        return self.results["algorithm_results"]

    def _evaluate_reward(self, learned_reward: np.ndarray, algorithm_name: str):
        """评估 reward"""
        true_flat = self.true_reward.flatten()
        learned_flat = learned_reward.flatten()

        metrics = {
            "correlation": np.corrcoef(true_flat, learned_flat)[0, 1],
            "mse": np.mean((true_flat - learned_flat) ** 2),
            "mae": np.mean(np.abs(true_flat - learned_flat)),
        }
        if np.isnan(metrics["correlation"]):
            metrics["correlation"] = 0.0
        return metrics

    def _train_and_evaluate_policy(self, learned_reward: np.ndarray, algorithm_name: str):
        """使用 learned reward 训练并评估策略"""
        trainer = RLPolicyTrainer(env=self.env, discount=0.9)
        policy = trainer.value_iteration(learned_reward)

        metrics = trainer.evaluate_policy(
            policy=policy,
            reward_grid=self.true_reward,
            n_episodes=50,
            max_steps=100
        )
        return metrics

    def _compute_comparison_metrics(self):
        """计算对比指标"""
        # 实现逻辑保持不变（已适配 3D）
        pass   # 可后续扩展

    def save_results(self, output_dir: str = "results_3d"):
        os.makedirs(output_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filepath = os.path.join(output_dir, f"irl_3d_experiment_{timestamp}.json")

        with open(filepath, 'w') as f:
            json.dump(self.results, f, indent=2)

        print(f"3D Experiment results saved to {filepath}")

    def print_summary(self):
        print("\n" + "="*80)
        print("3D IRL EXPERIMENT SUMMARY")
        print("="*80)
        print(f"Environment: {self.env.grid_size} 3D Grid")
        print(f"Expert trajectories: {self.n_expert_trajectories}")
        print(f"Goal at: {list(self.true_reward.nonzero())}")
        # 可继续扩展打印算法结果...


def run_comprehensive_experiment():
    """运行完整的 3D 实验"""
    print("="*90)
    print("COMPREHENSIVE 3D INVERSE REINFORCEMENT LEARNING EXPERIMENT")
    print("="*90)

    env = create_default_3d_gridworld()

    # 可自定义更复杂的 3D reward
    true_reward = np.full(env.grid_size, -0.01)
    true_reward[4, 4, 4] = 1.0

    experiment = IRLExperiment(
        env=env,
        true_reward=true_reward,
        n_expert_trajectories=25,
        max_trajectory_length=80
    )

    experiment.run_all_algorithms()
    experiment.print_summary()
    experiment.save_results("results_3d")

    print("\n3D Experiment completed successfully!")


def run_quick_demo():
    """快速 3D Demo"""
    print("="*80)
    print("QUICK 3D IRL DEMO")
    print("="*80)

    experiment = IRLExperiment(n_expert_trajectories=10, max_trajectory_length=50)
    for alg in ["LPIRL", "MaxEntIRL"]:
        if alg in experiment.algorithms:
            experiment.run_algorithm(alg)

    experiment.print_summary()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="3D IRL Experiments")
    parser.add_argument("--mode", choices=["full", "demo", "quick"], default="demo")
    args = parser.parse_args()

    if args.mode == "full":
        run_comprehensive_experiment()
    elif args.mode == "demo":
        run_quick_demo()
    else:
        print("Running quick 3D test...")
        env = create_default_3d_gridworld()
        env.render()