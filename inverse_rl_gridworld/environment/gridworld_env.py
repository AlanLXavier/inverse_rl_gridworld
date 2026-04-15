"""
3D Grid World Environment for Inverse Reinforcement Learning
最终稳定版 - 兼容 PyVista + 支持 RL/IRL 所需全部接口
"""

import numpy as np
from enum import Enum
from typing import Tuple, List, Dict, Optional

try:
    import pyvista as pv
    PYVISTA_AVAILABLE = True
except ImportError:
    PYVISTA_AVAILABLE = False
    print("Warning: PyVista not installed.")


class Action(Enum):
    PLUS_X = 0
    MINUS_X = 1
    PLUS_Y = 2
    MINUS_Y = 3
    PLUS_Z = 4
    MINUS_Z = 5


class GridWorldEnv:
    def __init__(self,
                 grid_size: Tuple[int, int, int] = (5, 5, 5),
                 obstacles: Optional[List[Tuple[int, int, int]]] = None,
                 terminal_states: Optional[Dict[Tuple[int, int, int], float]] = None,
                 start_state: Tuple[int, int, int] = (0, 0, 0),
                 reward_grid: Optional[np.ndarray] = None,
                 noise: float = 0.1):

        self.grid_size = grid_size
        self.x_size, self.y_size, self.z_size = grid_size

        self.obstacles = obstacles or []
        self.terminal_states = terminal_states or {(self.x_size - 1, self.y_size - 1, self.z_size - 1): 1.0}
        self.start_state = start_state
        self.current_state = start_state

        self.reward_grid = reward_grid if reward_grid is not None else np.full(grid_size, -0.01)
        self.noise = noise

        self.action_map = {
            Action.PLUS_X: (1, 0, 0),
            Action.MINUS_X: (-1, 0, 0),
            Action.PLUS_Y: (0, 1, 0),
            Action.MINUS_Y: (0, -1, 0),
            Action.PLUS_Z: (0, 0, 1),
            Action.MINUS_Z: (0, 0, -1),
        }

    # ---------------------------------------------------------
    # Core environment functions
    # ---------------------------------------------------------
    def reset(self):
        self.current_state = self.start_state
        return self.current_state

    def _is_valid_state(self, state):
        x, y, z = state
        return 0 <= x < self.x_size and 0 <= y < self.y_size and 0 <= z < self.z_size

    def _is_terminal(self, state):
        return state in self.terminal_states

    def _is_obstacle(self, state):
        return state in self.obstacles

    def step(self, action: Action):
        if np.random.random() < self.noise:
            action = np.random.choice(list(Action))

        dx, dy, dz = self.action_map[action]
        nx, ny, nz = np.array(self.current_state) + np.array([dx, dy, dz])
        next_state = (nx, ny, nz)

        if not self._is_valid_state(next_state) or next_state in self.obstacles:
            next_state = self.current_state

        done = next_state in self.terminal_states
        reward = self.terminal_states.get(next_state, self.reward_grid[next_state])

        self.current_state = next_state
        return next_state, reward, done, {}

    # ---------------------------------------------------------
    # RL/IRL required functions
    # ---------------------------------------------------------
    def get_all_states(self):
        states = []
        for x in range(self.x_size):
            for y in range(self.y_size):
                for z in range(self.z_size):
                    s = (x, y, z)
                    if s not in self.obstacles:
                        states.append(s)
        return states

    def get_transition_probability(self, state, action, next_state):
        dx, dy, dz = self.action_map[action]
        intended = (state[0] + dx, state[1] + dy, state[2] + dz)

        if not self._is_valid_state(intended) or intended in self.obstacles:
            intended = state

        nA = len(Action)
        noise_prob = self.noise / nA
        main_prob = 1.0 - self.noise

        prob = 0.0
        if next_state == intended:
            prob += main_prob

        for a in Action:
            dx2, dy2, dz2 = self.action_map[a]
            ns2 = (state[0] + dx2, state[1] + dy2, state[2] + dz2)

            if not self._is_valid_state(ns2) or ns2 in self.obstacles:
                ns2 = state

            if ns2 == next_state:
                prob += noise_prob

        return prob

    # ---------------------------------------------------------
    # 3D State Features (for IRL)
    # ---------------------------------------------------------
    def get_state_features(self, state):
        x, y, z = state
        X, Y, Z = self.grid_size
        idx = x * (Y * Z) + y * Z + z
        features = np.zeros(X * Y * Z, dtype=float)
        features[idx] = 1.0
        return features

    # ---------------------------------------------------------
    # Text rendering
    # ---------------------------------------------------------
    def render(self):
        print("=" * 80)
        print("3D GridWorld - Small Car Obstacle Avoidance")
        print(f"Grid Size: {self.grid_size} | Current: {self.current_state}")
        print("=" * 80)

        for z in range(self.z_size):
            print(f"\n=== Z Layer = {z} ===")
            grid = np.full((self.x_size, self.y_size), ' . ', dtype='<U3')

            for ox, oy, oz in self.obstacles:
                if oz == z:
                    grid[ox, oy] = ' X '

            for (gx, gy, gz), _ in self.terminal_states.items():
                if gz == z:
                    grid[gx, gy] = ' + '

            cx, cy, cz = self.current_state
            if cz == z:
                grid[cx, cy] = ' A '

            print("+" + "---+" * self.y_size)
            for row in grid:
                print("|" + "|".join(row) + "|")
            print("+" + "---+" * self.y_size)

        print("\nLegend: A=Agent  X=Obstacle  +=Goal  .=Empty")

    # ---------------------------------------------------------
    # PyVista 3D rendering (single state)
    # ---------------------------------------------------------
    def render_3d(self, show=True):
        if not PYVISTA_AVAILABLE:
            print("PyVista not installed. Falling back to text render.")
            self.render()
            return

        plotter = pv.Plotter(window_size=(1400, 900))
        plotter.set_background('white')

        voxel_data = np.zeros((self.x_size, self.y_size, self.z_size), dtype=np.uint8)

        for x, y, z in self.obstacles:
            voxel_data[x, y, z] = 1
        sx, sy, sz = self.start_state
        voxel_data[sx, sy, sz] = 2
        for (gx, gy, gz), _ in self.terminal_states.items():
            voxel_data[gx, gy, gz] = 3
        cx, cy, cz = self.current_state
        voxel_data[cx, cy, cz] = 4

        grid = pv.UniformGrid()
        grid.dimensions = np.array([self.x_size, self.y_size, self.z_size]) + 1
        grid.spacing = (1.0, 1.0, 1.0)
        grid.origin = (0.0, 0.0, 0.0)
        grid.cell_data["label"] = voxel_data.flatten(order="F")

        def safe_add_mesh(threshold_range, color, label, opacity=1.0):
            try:
                mesh = grid.threshold(threshold_range, scalars="label")
                if mesh.n_cells > 0:
                    plotter.add_mesh(mesh, color=color, opacity=opacity, show_edges=True, label=label)
            except:
                pass

        safe_add_mesh(0.5, "lightblue", "Empty", opacity=0.12)
        safe_add_mesh([0.5, 1.5], "dimgray", "Obstacle", opacity=0.95)
        safe_add_mesh([1.5, 2.5], "limegreen", "Start", opacity=1.0)
        safe_add_mesh([2.5, 3.5], "gold", "Goal", opacity=1.0)
        safe_add_mesh([3.5, 4.5], "red", "Agent", opacity=1.0)

        plotter.add_axes(interactive=True)
        plotter.add_legend()
        plotter.add_text(
            f"3D Small Car Obstacle Avoidance\nGrid: {self.grid_size} | Position: {self.current_state}",
            position="upper_edge", font_size=14, color="black"
        )
        plotter.show_grid(color="gray")

        if show:
            plotter.show()

    # ---------------------------------------------------------
    # PyVista 3D trajectory rendering (fixed version)
    # ---------------------------------------------------------
    def render_trajectory_3d(self, trajectory, show=True):
        if not PYVISTA_AVAILABLE:
            print("PyVista not installed. Showing states only:")
            for s in trajectory.states:
                print(s)
            return

        import pyvista as pv

        plotter = pv.Plotter(window_size=(1400, 900))
        plotter.set_background("white")

        # Draw environment
        voxel_data = np.zeros((self.x_size, self.y_size, self.z_size), dtype=np.uint8)
        for x, y, z in self.obstacles:
            voxel_data[x, y, z] = 1
        for (gx, gy, gz), _ in self.terminal_states.items():
            voxel_data[gx, gy, gz] = 2

        grid = pv.UniformGrid()
        grid.dimensions = np.array([self.x_size, self.y_size, self.z_size]) + 1
        grid.spacing = (1, 1, 1)
        grid.origin = (0, 0, 0)
        grid.cell_data["label"] = voxel_data.flatten(order="F")

        plotter.add_mesh(grid.threshold([0.5, 1.5]), color="gray", opacity=0.8, label="Obstacle")
        plotter.add_mesh(grid.threshold([1.5, 2.5]), color="gold", opacity=1.0, label="Goal")

        # Draw trajectory
        pts = np.array(trajectory.states)
        pts = pts + 0.5  # shift to voxel centers

        # Add points
        plotter.add_points(pts, color="blue", point_size=12)

        # Build polyline connectivity
        if len(pts) >= 2:
            n = len(pts)
            lines = []
            for i in range(n - 1):
                lines.extend([2, i, i + 1])
            lines = np.array(lines)

            poly = pv.PolyData()
            poly.points = pts
            poly.lines = lines
            plotter.add_mesh(poly, color="red", line_width=4)

        plotter.add_axes()
        plotter.add_legend()

        if show:
            plotter.show()


# ---------------------------------------------------------
# Default environment factory
# ---------------------------------------------------------
def create_default_3d_gridworld() -> GridWorldEnv:
    grid_size = (5, 5, 5)
    obstacles = [
        (1, 1, 1), (1, 1, 2), (2, 2, 2), (3, 1, 3),
        (2, 3, 1), (4, 2, 4), (3, 3, 3), (2, 2, 0), (1, 3, 2)
    ]
    terminal_states = {(4, 4, 4): 1.0}
    start_state = (0, 0, 0)
    reward_grid = np.full(grid_size, -0.01)

    return GridWorldEnv(
        grid_size=grid_size,
        obstacles=obstacles,
        terminal_states=terminal_states,
        start_state=start_state,
        reward_grid=reward_grid,
        noise=0.1
    )
