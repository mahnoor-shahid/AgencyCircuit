"""
Configuration file for Agency Circuit experiments.
Contains all hyperparameters as specified in the research paper.
"""

import torch

class Config:
    """Configuration class containing all hyperparameters for the Agency Circuit."""
    
    # Device configuration
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Environment parameters
    GRID_SIZE = 20
    MAX_EPISODE_STEPS = 500
    TRAP_SIZE = 5
    TRAP_CENTER = (10, 10)  # Center of the 20x20 grid
    
    # Reward structure
    REWARD_GOAL = 10.0
    REWARD_WALL = -1.0
    REWARD_STEP = -0.01
    REWARD_TRAP = -0.1
    
    # Shared RL parameters
    LEARNING_RATE = 1e-4
    GAMMA = 0.99
    REPLAY_BUFFER_SIZE = 50000
    DQN_HIDDEN_LAYERS = [256, 256]
    TARGET_UPDATE_FREQ = 1000
    BATCH_SIZE = 32
    
    # Exploration parameters
    EPSILON_START = 1.0
    EPSILON_END = 0.1
    EPSILON_DECAY_STEPS = 100000
    
    # Agency Circuit specific parameters
    HELPLESSNESS_THRESHOLD = 0.8  # θ_h
    HISTORY_LENGTH = 50  # k
    CONTROL_DECAY = 0.995  # δ
    PREDICTION_HORIZON = 20  # N for DRN training
    COOLDOWN_STEPS = 20  # Cooldown period N_cooldown for CEM interventions
    
    # Network architectures
    DRN_HIDDEN_SIZE = 128  # GRU hidden size
    MPFC_HIDDEN_LAYERS = [64, 32]
    
    # Training parameters
    TRAINING_STEPS = 200000
    EVALUATION_FREQ = 5000
    EVALUATION_EPISODES = 100
    
    # Micro-action set (same as regular actions in this environment)
    MICRO_ACTIONS = [0, 1, 2, 3]  # up, down, left, right
    
    # Experiment parameters
    SENSITIVITY_THRESHOLDS = [0.1, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95]
    NUM_SEEDS = 5
    
    # ICM parameters (for baseline)
    ICM_BETA = 0.2
    ICM_ETA = 0.01
    ICM_FEATURE_DIM = 64
