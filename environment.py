"""
Deceptive Trap Environment implementation.
A 20x20 gridworld with a central trap zone designed to induce policy collapse.
"""

import numpy as np
import torch
from typing import Tuple, Dict, Any
from config import Config

class DeceptiveTrapEnvironment:
    """
    The Deceptive Trap environment as described in the paper.
    
    - 20x20 gridworld
    - Central 5x5 trap zone with punishing rewards
    - Sparse goal reward
    - Deterministic transitions
    """
    
    def __init__(self):
        self.grid_size = Config.GRID_SIZE
        self.max_steps = Config.MAX_EPISODE_STEPS
        
        # Define trap zone boundaries
        trap_start = Config.TRAP_CENTER[0] - Config.TRAP_SIZE // 2
        trap_end = Config.TRAP_CENTER[0] + Config.TRAP_SIZE // 2 + 1
        self.trap_zone = (trap_start, trap_end, trap_start, trap_end)
        
        # Action mappings: 0=up, 1=down, 2=left, 3=right
        self.action_map = {
            0: (-1, 0),  # up
            1: (1, 0),   # down
            2: (0, -1),  # left
            3: (0, 1)    # right
        }
        
        # Environment state
        self.agent_pos = None
        self.goal_pos = (19, 19)  # Bottom-right corner
        self.start_pos = (0, 0)   # Top-left corner
        self.step_count = 0
        
        # Walls (optional - can be added for more complexity)
        self.walls = set()
        
    def reset(self) -> torch.Tensor:
        """Reset environment and return initial state."""
        self.agent_pos = self.start_pos
        self.step_count = 0
        return self._get_state()
    
    def step(self, action: int) -> Tuple[torch.Tensor, float, bool, Dict[str, Any]]:
        """
        Execute action and return (next_state, reward, done, info).
        
        Args:
            action: Integer action (0=up, 1=down, 2=left, 3=right)
            
        Returns:
            next_state: One-hot encoded state tensor
            reward: Scalar reward
            done: Boolean indicating episode termination
            info: Dictionary with additional information
        """
        self.step_count += 1
        
        # Calculate next position
        dx, dy = self.action_map[action]
        next_x = self.agent_pos[0] + dx
        next_y = self.agent_pos[1] + dy
        
        # Check bounds and walls
        if (next_x < 0 or next_x >= self.grid_size or 
            next_y < 0 or next_y >= self.grid_size or
            (next_x, next_y) in self.walls):
            # Hit wall or boundary
            reward = Config.REWARD_WALL
            next_state = self._get_state()
            done = self.step_count >= self.max_steps
            info = {'hit_wall': True, 'in_trap': self._in_trap_zone()}
            return next_state, reward, done, info
        
        # Update position
        self.agent_pos = (next_x, next_y)
        
        # Calculate reward
        reward = self._calculate_reward()
        
        # Check if done
        done = (self.agent_pos == self.goal_pos or 
                self.step_count >= self.max_steps)
        
        # Get next state
        next_state = self._get_state()
        
        info = {
            'hit_wall': False,
            'in_trap': self._in_trap_zone(),
            'reached_goal': self.agent_pos == self.goal_pos,
            'step_count': self.step_count
        }
        
        return next_state, reward, done, info
    
    def _get_state(self) -> torch.Tensor:
        """Convert current position to one-hot encoded state vector."""
        state = torch.zeros(self.grid_size * self.grid_size, dtype=torch.float32)
        idx = self.agent_pos[0] * self.grid_size + self.agent_pos[1]
        state[idx] = 1.0
        return state
    
    def _calculate_reward(self) -> float:
        """Calculate reward based on current position."""
        if self.agent_pos == self.goal_pos:
            return Config.REWARD_GOAL
        elif self._in_trap_zone():
            return Config.REWARD_TRAP
        else:
            return Config.REWARD_STEP
    
    def _in_trap_zone(self) -> bool:
        """Check if agent is currently in the trap zone."""
        x, y = self.agent_pos
        return (self.trap_zone[0] <= x < self.trap_zone[1] and 
                self.trap_zone[2] <= y < self.trap_zone[3])
    
    def get_state_size(self) -> int:
        """Return the size of the state space."""
        return self.grid_size * self.grid_size
    
    def get_action_size(self) -> int:
        """Return the size of the action space."""
        return 4
    
    def render(self) -> str:
        """Simple text rendering of the environment."""
        grid = [['.' for _ in range(self.grid_size)] for _ in range(self.grid_size)]
        
        # Mark trap zone
        for x in range(self.trap_zone[0], self.trap_zone[1]):
            for y in range(self.trap_zone[2], self.trap_zone[3]):
                grid[x][y] = 'T'
        
        # Mark walls
        for x, y in self.walls:
            grid[x][y] = '#'
        
        # Mark goal
        grid[self.goal_pos[0]][self.goal_pos[1]] = 'G'
        
        # Mark agent
        grid[self.agent_pos[0]][self.agent_pos[1]] = 'A'
        
        # Convert to string
        return '\n'.join([''.join(row) for row in grid])


class StickyTrapEnvironment(DeceptiveTrapEnvironment):
    """
    Variant environment where actions inside the trap zone fail with 90% probability
    (no movement) and yield the standard trap penalty. Used for zero-shot tests.
    """
    def step(self, action: int) -> Tuple[torch.Tensor, float, bool, Dict[str, Any]]:
        self.step_count += 1

        # Determine if in trap before applying action
        in_trap_before = self._in_trap_zone()

        # Sticky behavior: if in trap, 90% chance of no movement
        moved = True
        if in_trap_before and np.random.rand() < 0.9:
            moved = False

        if moved:
            dx, dy = self.action_map[action]
            next_x = self.agent_pos[0] + dx
            next_y = self.agent_pos[1] + dy
            if (next_x < 0 or next_x >= self.grid_size or 
                next_y < 0 or next_y >= self.grid_size or
                (next_x, next_y) in self.walls):
                reward = Config.REWARD_WALL
                next_state = self._get_state()
                done = self.step_count >= self.max_steps
                info = {'hit_wall': True, 'in_trap': self._in_trap_zone()}
                return next_state, reward, done, info
            self.agent_pos = (next_x, next_y)

        # Reward: if we were in trap before the action, apply trap penalty regardless of move
        if in_trap_before:
            reward = Config.REWARD_TRAP
        else:
            reward = self._calculate_reward()

        done = (self.agent_pos == self.goal_pos or self.step_count >= self.max_steps)
        next_state = self._get_state()
        info = {
            'hit_wall': False,
            'in_trap': self._in_trap_zone(),
            'reached_goal': self.agent_pos == self.goal_pos,
            'step_count': self.step_count
        }
        return next_state, reward, done, info


class TeleporterTrapEnvironment(DeceptiveTrapEnvironment):
    """
    Variant where any action taken inside the trap zone instantly teleports the agent
    back to the start position and yields the trap penalty.
    """
    def step(self, action: int) -> Tuple[torch.Tensor, float, bool, Dict[str, Any]]:
        self.step_count += 1

        if self._in_trap_zone():
            # Teleport to start on any action in trap
            self.agent_pos = self.start_pos
            reward = Config.REWARD_TRAP
            done = self.step_count >= self.max_steps
            next_state = self._get_state()
            info = {
                'hit_wall': False,
                'in_trap': self._in_trap_zone(),
                'reached_goal': self.agent_pos == self.goal_pos,
                'step_count': self.step_count
            }
            return next_state, reward, done, info

        # Otherwise, behave like base environment
        return super().step(action)
