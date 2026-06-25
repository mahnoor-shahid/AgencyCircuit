"""
Baseline implementations: DQN and DQN+ICM.
These serve as comparison baselines for the Agency Circuit.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple, Optional, Dict, Any
from collections import deque
import random
from config import Config

class DQNNetwork(nn.Module):
    """Deep Q-Network implementation."""
    
    def __init__(self, state_size: int, action_size: int):
        super(DQNNetwork, self).__init__()
        
        layers = []
        prev_size = state_size
        
        for hidden_size in Config.DQN_HIDDEN_LAYERS:
            layers.extend([
                nn.Linear(prev_size, hidden_size),
                nn.ReLU()
            ])
            prev_size = hidden_size
        
        layers.append(nn.Linear(prev_size, action_size))
        
        self.network = nn.Sequential(*layers)
    
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.network(state)


class ReplayBuffer:
    """Experience replay buffer for DQN training."""
    
    def __init__(self, capacity: int = Config.REPLAY_BUFFER_SIZE):
        self.buffer = deque(maxlen=capacity)
    
    def push(self, state, action, reward, next_state, done):
        """Add a transition to the buffer."""
        self.buffer.append((state, action, reward, next_state, done))
    
    def sample(self, batch_size: int):
        """Sample a batch of transitions."""
        batch = random.sample(self.buffer, batch_size)
        
        states = torch.stack([t[0] for t in batch])
        actions = torch.tensor([t[1] for t in batch], dtype=torch.long)
        rewards = torch.tensor([t[2] for t in batch], dtype=torch.float32)
        next_states = torch.stack([t[3] for t in batch])
        dones = torch.tensor([t[4] for t in batch], dtype=torch.bool)
        
        return states, actions, rewards, next_states, dones
    
    def __len__(self):
        return len(self.buffer)


class DQNAgent:
    """Standard DQN agent with epsilon-greedy exploration."""
    
    def __init__(self, state_size: int, action_size: int):
        self.state_size = state_size
        self.action_size = action_size
        
        # Networks
        self.q_network = DQNNetwork(state_size, action_size).to(Config.DEVICE)
        self.target_network = DQNNetwork(state_size, action_size).to(Config.DEVICE)
        self.optimizer = torch.optim.Adam(self.q_network.parameters(), lr=Config.LEARNING_RATE)
        
        # Replay buffer
        self.memory = ReplayBuffer()
        
        # Exploration parameters
        self.epsilon = Config.EPSILON_START
        self.epsilon_decay = (Config.EPSILON_START - Config.EPSILON_END) / Config.EPSILON_DECAY_STEPS
        
        # Training parameters
        self.update_target_every = Config.TARGET_UPDATE_FREQ
        self.steps = 0
        
        # Initialize target network
        self.update_target_network()
    
    def select_action(self, state: torch.Tensor, training: bool = True) -> int:
        """Select action using epsilon-greedy policy."""
        if training and random.random() < self.epsilon:
            return random.randrange(self.action_size)
        
        with torch.no_grad():
            state = state.unsqueeze(0).to(Config.DEVICE)
            q_values = self.q_network(state)
            return q_values.argmax().item()
    
    def store_transition(self, state, action, reward, next_state, done):
        """Store transition in replay buffer."""
        self.memory.push(state, action, reward, next_state, done)
    
    def train(self) -> Optional[float]:
        """Train the DQN agent."""
        if len(self.memory) < Config.BATCH_SIZE:
            return None
        
        # Sample batch
        states, actions, rewards, next_states, dones = self.memory.sample(Config.BATCH_SIZE)
        states = states.to(Config.DEVICE)
        actions = actions.to(Config.DEVICE)
        rewards = rewards.to(Config.DEVICE)
        next_states = next_states.to(Config.DEVICE)
        dones = dones.to(Config.DEVICE)
        
        # Current Q values
        current_q_values = self.q_network(states).gather(1, actions.unsqueeze(1))
        
        # Next Q values from target network
        with torch.no_grad():
            next_q_values = self.target_network(next_states).max(1)[0]
            target_q_values = rewards + (Config.GAMMA * next_q_values * ~dones)
        
        # Compute loss
        loss = F.mse_loss(current_q_values.squeeze(), target_q_values)
        
        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        # Update exploration
        if self.epsilon > Config.EPSILON_END:
            self.epsilon -= self.epsilon_decay
        
        # Update target network
        self.steps += 1
        if self.steps % self.update_target_every == 0:
            self.update_target_network()
        
        return loss.item()
    
    def update_target_network(self):
        """Copy weights from main network to target network."""
        self.target_network.load_state_dict(self.q_network.state_dict())
    
    def get_state_dict(self):
        """Get state dictionary for saving."""
        return {
            'q_network': self.q_network.state_dict(),
            'target_network': self.target_network.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'steps': self.steps
        }
    
    def load_state_dict(self, state_dict):
        """Load state dictionary."""
        self.q_network.load_state_dict(state_dict['q_network'])
        self.target_network.load_state_dict(state_dict['target_network'])
        self.optimizer.load_state_dict(state_dict['optimizer'])
        self.epsilon = state_dict['epsilon']
        self.steps = state_dict['steps']


class ICMNetwork(nn.Module):
    """Intrinsic Curiosity Module network."""
    
    def __init__(self, state_size: int, action_size: int, feature_dim: int = Config.ICM_FEATURE_DIM):
        super(ICMNetwork, self).__init__()
        
        self.feature_dim = feature_dim
        
        # Feature encoder
        self.feature_encoder = nn.Sequential(
            nn.Linear(state_size, 128),
            nn.ReLU(),
            nn.Linear(128, feature_dim)
        )
        
        # Inverse model (predicts action from state features)
        self.inverse_model = nn.Sequential(
            nn.Linear(feature_dim * 2, 128),
            nn.ReLU(),
            nn.Linear(128, action_size)
        )
        
        # Forward model (predicts next state features from current features and action)
        self.forward_model = nn.Sequential(
            nn.Linear(feature_dim + action_size, 128),
            nn.ReLU(),
            nn.Linear(128, feature_dim)
        )
    
    def forward(self, state, next_state, action):
        """Forward pass through ICM."""
        # Encode states
        state_features = self.feature_encoder(state)
        next_state_features = self.feature_encoder(next_state)
        
        # Inverse model prediction
        inverse_input = torch.cat([state_features, next_state_features], dim=1)
        predicted_action = self.inverse_model(inverse_input)
        
        # Forward model prediction
        action_onehot = F.one_hot(action, num_classes=4).float()
        forward_input = torch.cat([state_features, action_onehot], dim=1)
        predicted_next_features = self.forward_model(forward_input)
        
        return predicted_action, predicted_next_features, next_state_features


class DQNICMAgent(DQNAgent):
    """DQN agent augmented with Intrinsic Curiosity Module."""
    
    def __init__(self, state_size: int, action_size: int):
        super().__init__(state_size, action_size)
        
        # ICM network
        self.icm = ICMNetwork(state_size, action_size).to(Config.DEVICE)
        self.icm_optimizer = torch.optim.Adam(self.icm.parameters(), lr=Config.LEARNING_RATE)
        
        # ICM parameters
        self.beta = Config.ICM_BETA  # Weight for forward loss
        self.eta = Config.ICM_ETA    # Weight for intrinsic reward
    
    def train(self) -> Optional[Dict[str, float]]:
        """Train both DQN and ICM."""
        if len(self.memory) < Config.BATCH_SIZE:
            return None
        
        # Sample batch
        states, actions, rewards, next_states, dones = self.memory.sample(Config.BATCH_SIZE)
        states = states.to(Config.DEVICE)
        actions = actions.to(Config.DEVICE)
        rewards = rewards.to(Config.DEVICE)
        next_states = next_states.to(Config.DEVICE)
        dones = dones.to(Config.DEVICE)
        
        # Train ICM
        predicted_actions, predicted_next_features, actual_next_features = self.icm(
            states, next_states, actions
        )
        
        # ICM losses
        inverse_loss = F.cross_entropy(predicted_actions, actions)
        forward_loss = F.mse_loss(predicted_next_features, actual_next_features.detach())
        icm_loss = (1 - self.beta) * inverse_loss + self.beta * forward_loss
        
        # Optimize ICM
        self.icm_optimizer.zero_grad()
        icm_loss.backward()
        self.icm_optimizer.step()
        
        # Calculate intrinsic rewards
        with torch.no_grad():
            intrinsic_rewards = self.eta * F.mse_loss(
                predicted_next_features, actual_next_features, reduction='none'
            ).mean(dim=1)
            
            # Combine extrinsic and intrinsic rewards
            total_rewards = rewards + intrinsic_rewards
        
        # Train DQN with combined rewards
        current_q_values = self.q_network(states).gather(1, actions.unsqueeze(1))
        
        with torch.no_grad():
            next_q_values = self.target_network(next_states).max(1)[0]
            target_q_values = total_rewards + (Config.GAMMA * next_q_values * ~dones)
        
        dqn_loss = F.mse_loss(current_q_values.squeeze(), target_q_values)
        
        # Optimize DQN
        self.optimizer.zero_grad()
        dqn_loss.backward()
        self.optimizer.step()
        
        # Update exploration and target network
        if self.epsilon > Config.EPSILON_END:
            self.epsilon -= self.epsilon_decay
        
        self.steps += 1
        if self.steps % self.update_target_every == 0:
            self.update_target_network()
        
        return {
            'dqn_loss': dqn_loss.item(),
            'icm_loss': icm_loss.item(),
            'inverse_loss': inverse_loss.item(),
            'forward_loss': forward_loss.item(),
            'intrinsic_reward_mean': intrinsic_rewards.mean().item()
        }
    
    def get_state_dict(self):
        """Get state dictionary for saving."""
        base_dict = super().get_state_dict()
        base_dict.update({
            'icm': self.icm.state_dict(),
            'icm_optimizer': self.icm_optimizer.state_dict()
        })
        return base_dict
    
    def load_state_dict(self, state_dict):
        """Load state dictionary."""
        super().load_state_dict(state_dict)
        if 'icm' in state_dict:
            self.icm.load_state_dict(state_dict['icm'])
            self.icm_optimizer.load_state_dict(state_dict['icm_optimizer'])
