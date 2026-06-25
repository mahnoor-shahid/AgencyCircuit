"""
Main Agency Circuit implementation.
Combines Neural State Assessor, Symbolic Reasoner, and Control Exertion Module.
"""

import torch
import numpy as np
from typing import Tuple, Dict, Any, List
from neural_state_assessor import NeuralStateAssessor
from config import Config

class SymbolicReasoner:
    """
    Symbolic reasoner that activates CEM based on predicates:
    IsHelpless ∧ InTrapZone ∧ ¬RecentlyIntervened
    """
    
    def __init__(self, threshold: float = Config.HELPLESSNESS_THRESHOLD):
        self.threshold = threshold
    
    def should_activate_cem(self, effective_helplessness: float, in_trap: bool, cooldown: int) -> bool:
        """
        Determine if CEM should be activated based on effective helplessness,
        trap membership, and cooldown timer.
        
        Args:
            effective_helplessness: Current effective helplessness value
            in_trap: Whether the state is in the predefined trap zone
            cooldown: Remaining cooldown steps before next intervention
            
        Returns:
            bool: True if CEM should be activated
        """
        is_helpless = effective_helplessness > self.threshold
        not_recent = cooldown <= 0
        return is_helpless and in_trap and not_recent


class ControlExertionModule:
    """
    Control Exertion Module (CEM) that selects micro-actions when activated.
    """
    
    def __init__(self, micro_actions: List[int] = Config.MICRO_ACTIONS):
        self.micro_actions = micro_actions
    
    def select_micro_action(self) -> int:
        """
        Select a micro-action uniformly at random from the micro-action set.
        
        Returns:
            int: Selected micro-action
        """
        return np.random.choice(self.micro_actions)


class AgencyCircuit:
    """
    Complete Agency Circuit implementation that augments a base RL agent.
    """
    
    def __init__(self, state_size: int, action_size: int, base_agent):
        self.state_size = state_size
        self.action_size = action_size
        self.base_agent = base_agent
        
        # Initialize components
        self.neural_assessor = NeuralStateAssessor(state_size, action_size)
        self.symbolic_reasoner = SymbolicReasoner()
        self.cem = ControlExertionModule()
        
        # History buffer for transitions
        self.history_buffer = []
        self.max_history_length = Config.REPLAY_BUFFER_SIZE
        
        # Internal state variables
        self.control_value = 0.0
        self.raw_helplessness = 0.0
        self.effective_helplessness = 0.0
        self.cem_feedback = 0
        
        # Statistics tracking
        self.stats = {
            'cem_activations': 0,
            'total_steps': 0,
            'trap_entries': 0,
            'escapes': 0
        }
        
        # Cooldown timer for CEM
        self.cooldown_t = 0
        
        # For mPFC training, store (prev_control, cem_feedback) events
        self.mpfc_feedback_log = []
    
    def select_action(self, state: torch.Tensor, 
                     training: bool = True) -> Tuple[int, Dict[str, Any]]:
        """
        Select action using the Agency Circuit algorithm.
        
        Args:
            state: Current state tensor
            training: Whether in training mode
            
        Returns:
            action: Selected action
            info: Dictionary with internal state information
        """
        # Step 1: Assess internal state
        recent_history = self.get_recent_history()
        
        (self.raw_helplessness, 
         self.effective_helplessness, 
         _) = self.neural_assessor.assess_state(recent_history, self.control_value)
        
        # Determine trap membership from one-hot state
        in_trap = self._state_in_trap(state)
        
        # Step 2: Symbolic reasoning and action selection
        if self.symbolic_reasoner.should_activate_cem(self.effective_helplessness, in_trap, self.cooldown_t):
            # Intervention mode - select micro-action
            action = self.cem.select_micro_action()
            self.cem_feedback = 1
            self.stats['cem_activations'] += 1
            # Reset cooldown
            self.cooldown_t = Config.COOLDOWN_STEPS
        else:
            # Default RL mode - use base agent
            action = self.base_agent.select_action(state, training)
            self.cem_feedback = 0
            # Decrement cooldown if active
            if self.cooldown_t > 0:
                self.cooldown_t = max(0, self.cooldown_t - 1)
        
        # Preserve previous control for training log
        prev_control_for_log = self.control_value

        # Update control value for next timestep
        self.control_value = self.neural_assessor.update_control(
            self.control_value, self.cem_feedback
        )
        
        # Log feedback event for mPFC training using previous control value
        self.mpfc_feedback_log.append((prev_control_for_log, self.cem_feedback))
        
        self.stats['total_steps'] += 1
        
        # Return action and internal state info
        info = {
            'raw_helplessness': self.raw_helplessness,
            'effective_helplessness': self.effective_helplessness,
            'control_value': self.control_value,
            'cem_active': self.cem_feedback == 1,
            'cem_activations': self.stats['cem_activations'],
            'in_trap': in_trap,
            'cooldown_t': self.cooldown_t
        }
        
        return action, info
    
    def store_transition(self, state: torch.Tensor, action: int, 
                        reward: float, next_state: torch.Tensor, done: bool):
        """
        Store transition in history buffer.
        
        Args:
            state: Current state
            action: Action taken
            reward: Reward received
            next_state: Next state
            done: Whether episode ended
        """
        transition = (state.clone(), action, reward, next_state.clone(), done)
        
        self.history_buffer.append(transition)
        
        # Maintain buffer size
        if len(self.history_buffer) > self.max_history_length:
            self.history_buffer.pop(0)
        
        # Also store in base agent's buffer
        self.base_agent.store_transition(state, action, reward, next_state, done)
    
    def get_recent_history(self) -> List[Tuple]:
        """
        Get recent history sequence for neural state assessment.
        
        Returns:
            List of recent transitions (up to history_length)
        """
        history_length = Config.HISTORY_LENGTH
        if len(self.history_buffer) <= history_length:
            return [(s, a, r, ns) for s, a, r, ns, _ in self.history_buffer]
        else:
            recent = self.history_buffer[-history_length:]
            return [(s, a, r, ns) for s, a, r, ns, _ in recent]
    
    def train(self) -> Dict[str, float]:
        """
        Train the Agency Circuit components.
        
        Returns:
            Dictionary with training losses
        """
        losses = {}
        
        # Train base RL agent
        base_loss = self.base_agent.train()
        if base_loss is not None:
            losses['base_agent'] = base_loss
        
        # Train neural state assessor if we have enough data
        if len(self.history_buffer) >= Config.BATCH_SIZE:
            # Sample batch for training
            batch_indices = np.random.choice(
                len(self.history_buffer) - Config.PREDICTION_HORIZON,
                size=min(Config.BATCH_SIZE, len(self.history_buffer) - Config.PREDICTION_HORIZON),
                replace=False
            )
            
            # Prepare DRN training data
            drn_transitions = []
            drn_returns = []
            
            # Prepare mPFC training data using actual logged feedback
            mpfc_prev_controls = []
            mpfc_feedbacks = []
            
            for idx in batch_indices:
                # Get sequence for DRN training
                seq_start = max(0, idx - Config.HISTORY_LENGTH)
                sequence = self.history_buffer[seq_start:idx+1]
                
                if len(sequence) > 0:
                    # Calculate N-step return for DRN target
                    n_step_return = 0.0
                    gamma_power = 1.0
                    
                    for i in range(min(Config.PREDICTION_HORIZON, 
                                     len(self.history_buffer) - idx)):
                        _, _, reward, _, _ = self.history_buffer[idx + i]
                        n_step_return += gamma_power * reward
                        gamma_power *= Config.GAMMA
                    
                    drn_transitions.append([(s, a, r, ns) for s, a, r, ns, _ in sequence])
                    drn_returns.append(n_step_return)
                
                # Use logged feedback if available
                if idx < len(self.mpfc_feedback_log):
                    prev_ctrl, feedback = self.mpfc_feedback_log[idx]
                    mpfc_prev_controls.append(prev_ctrl)
                    mpfc_feedbacks.append(feedback)
            
            # Train DRN
            if drn_transitions:
                drn_loss = self.neural_assessor.train_drn(drn_transitions, drn_returns)
                if drn_loss is not None:
                    losses['drn'] = drn_loss
            
            # Train mPFC
            if mpfc_prev_controls:
                mpfc_loss = self.neural_assessor.train_mpfc(mpfc_prev_controls, mpfc_feedbacks)
                if mpfc_loss is not None:
                    losses['mpfc'] = mpfc_loss
        
        return losses
    
    def reset_episode(self):
        """Reset for new episode."""
        self.control_value = 0.0
        self.raw_helplessness = 0.0
        self.effective_helplessness = 0.0
        self.cem_feedback = 0
        self.cooldown_t = 0
        self.mpfc_feedback_log.clear()
        self.neural_assessor.reset_hidden_state()
        
        if hasattr(self.base_agent, 'reset_episode'):
            self.base_agent.reset_episode()
    
    def get_internal_state(self) -> Dict[str, float]:
        """Get current internal state for monitoring."""
        return {
            'raw_helplessness': self.raw_helplessness,
            'effective_helplessness': self.effective_helplessness,
            'control_value': self.control_value,
            'cem_feedback': self.cem_feedback
        }
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get training and performance statistics."""
        stats = self.stats.copy()
        if self.stats['total_steps'] > 0:
            stats['cem_activation_rate'] = self.stats['cem_activations'] / self.stats['total_steps']
        else:
            stats['cem_activation_rate'] = 0.0
        return stats

    def _state_in_trap(self, state: torch.Tensor) -> bool:
        """Infer trap membership from one-hot state using Config trap geometry."""
        # Derive grid size from state size
        grid_size = int(np.sqrt(self.state_size))
        # Index of 1 in one-hot
        idx = int(torch.argmax(state).item())
        x = idx // grid_size
        y = idx % grid_size
        # Compute trap bounds from Config
        trap_start = Config.TRAP_CENTER[0] - Config.TRAP_SIZE // 2
        trap_end = Config.TRAP_CENTER[0] + Config.TRAP_SIZE // 2 + 1
        in_trap_x = trap_start <= x < trap_end
        in_trap_y = trap_start <= y < trap_end
        return in_trap_x and in_trap_y
    
    def save_models(self, filepath: str):
        """Save all model parameters."""
        checkpoint = {
            'neural_assessor_drn': self.neural_assessor.drn_net.state_dict(),
            'neural_assessor_mpfc': self.neural_assessor.mpfc_net.state_dict(),
            'base_agent': self.base_agent.get_state_dict() if hasattr(self.base_agent, 'get_state_dict') else None,
            'stats': self.stats
        }
        torch.save(checkpoint, filepath)
    
    def load_models(self, filepath: str):
        """Load all model parameters."""
        checkpoint = torch.load(filepath, map_location=Config.DEVICE)
        
        self.neural_assessor.drn_net.load_state_dict(checkpoint['neural_assessor_drn'])
        self.neural_assessor.mpfc_net.load_state_dict(checkpoint['neural_assessor_mpfc'])
        
        if checkpoint['base_agent'] is not None and hasattr(self.base_agent, 'load_state_dict'):
            self.base_agent.load_state_dict(checkpoint['base_agent'])
        
        if 'stats' in checkpoint:
            self.stats = checkpoint['stats']
