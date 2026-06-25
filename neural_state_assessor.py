"""
Neural State Assessor implementation.
Contains the DRN_Net (helplessness network) and mPFC_Net (control network).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional
from config import Config

class DRNNet(nn.Module):
    """
    Helplessness Network (DRN_Net) - GRU-based network that processes
    history sequences to predict raw helplessness values.
    """
    
    def __init__(self, state_size: int, action_size: int):
        super(DRNNet, self).__init__()
        
        # Input size: state + action + reward + next_state
        self.input_size = state_size + 1 + 1 + state_size  # state, action, reward, next_state
        self.hidden_size = Config.DRN_HIDDEN_SIZE
        
        # GRU layer for processing history sequences
        self.gru = nn.GRU(
            input_size=self.input_size,
            hidden_size=self.hidden_size,
            batch_first=True
        )
        
        # Output layer to produce helplessness value
        self.output_layer = nn.Linear(self.hidden_size, 1)
        
    def forward(self, history_sequence: torch.Tensor, 
                hidden: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through the helplessness network.
        
        Args:
            history_sequence: Tensor of shape (batch_size, seq_len, input_size)
            hidden: Optional hidden state from previous timestep
            
        Returns:
            helplessness: Raw helplessness values (batch_size, 1)
            hidden: Updated hidden state
        """
        # Process sequence through GRU
        gru_output, hidden = self.gru(history_sequence, hidden)
        
        # Take the last output for helplessness prediction
        last_output = gru_output[:, -1, :]  # (batch_size, hidden_size)
        
        # Apply sigmoid to get helplessness in [0, 1]
        helplessness = torch.sigmoid(self.output_layer(last_output))
        
        return helplessness, hidden
    
    def prepare_history_input(self, transitions: list) -> torch.Tensor:
        """
        Prepare history transitions for input to the network.
        
        Args:
            transitions: List of (state, action, reward, next_state) tuples
            
        Returns:
            input_tensor: Formatted tensor for GRU input
        """
        batch_inputs = []
        
        for state, action, reward, next_state in transitions:
            # Convert action to one-hot if needed
            action_tensor = torch.tensor([action], dtype=torch.float32)
            reward_tensor = torch.tensor([reward], dtype=torch.float32)
            
            # Concatenate all components
            input_vec = torch.cat([
                state.flatten(),
                action_tensor,
                reward_tensor,
                next_state.flatten()
            ])
            
            batch_inputs.append(input_vec)
        
        # Stack into sequence tensor
        return torch.stack(batch_inputs).unsqueeze(0)  # Add batch dimension


class mPFCNet(nn.Module):
    """
    Control Network (mPFC_Net) - Feed-forward network that updates
    control values based on CEM feedback signals.
    """
    
    def __init__(self):
        super(mPFCNet, self).__init__()
        
        # Input: previous control value + CEM feedback signal
        self.input_size = 2
        
        # Hidden layers
        layers = []
        prev_size = self.input_size
        
        for hidden_size in Config.MPFC_HIDDEN_LAYERS:
            layers.extend([
                nn.Linear(prev_size, hidden_size),
                nn.ReLU()
            ])
            prev_size = hidden_size
        
        # Output layer
        layers.append(nn.Linear(prev_size, 1))
        
        self.network = nn.Sequential(*layers)
        
    def forward(self, prev_control: torch.Tensor, 
                cem_feedback: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the control network.
        
        Args:
            prev_control: Previous control value (batch_size, 1)
            cem_feedback: CEM feedback signal (batch_size, 1)
            
        Returns:
            control: Updated control value (batch_size, 1)
        """
        # Concatenate inputs
        input_tensor = torch.cat([prev_control, cem_feedback], dim=-1)
        
        # Process through network and apply sigmoid
        control = torch.sigmoid(self.network(input_tensor))
        
        return control


class NeuralStateAssessor:
    """
    Complete Neural State Assessor that combines DRN_Net and mPFC_Net
    to produce effective helplessness assessments.
    """
    
    def __init__(self, state_size: int, action_size: int):
        self.state_size = state_size
        self.action_size = action_size
        
        # Initialize networks
        self.drn_net = DRNNet(state_size, action_size).to(Config.DEVICE)
        self.mpfc_net = mPFCNet().to(Config.DEVICE)
        
        # Optimizers
        self.drn_optimizer = torch.optim.Adam(
            self.drn_net.parameters(), 
            lr=Config.LEARNING_RATE
        )
        self.mpfc_optimizer = torch.optim.Adam(
            self.mpfc_net.parameters(), 
            lr=Config.LEARNING_RATE
        )
        
        # Hidden state for GRU
        self.drn_hidden = None
        
        # Running normalization for DRN negative returns
        self.running_max_neg_return = 1e-6  # avoid divide-by-zero
        
    def assess_state(self, history_sequence: list, 
                    prev_control: float) -> Tuple[float, float, float]:
        """
        Assess the current internal state and return helplessness values.
        
        Args:
            history_sequence: List of recent transitions
            prev_control: Previous control value
            
        Returns:
            raw_helplessness: Raw helplessness from DRN_Net
            effective_helplessness: Effective helplessness after control inhibition
            current_control: Current control value (for next timestep)
        """
        self.drn_net.eval()
        self.mpfc_net.eval()
        
        with torch.no_grad():
            # Prepare history input
            if len(history_sequence) > 0:
                history_tensor = self.drn_net.prepare_history_input(history_sequence)
                history_tensor = history_tensor.to(Config.DEVICE)
                
                # Get raw helplessness
                raw_helplessness, self.drn_hidden = self.drn_net(
                    history_tensor, self.drn_hidden
                )
                raw_helplessness = raw_helplessness.item()
            else:
                raw_helplessness = 0.0
            
            # Calculate effective helplessness
            effective_helplessness = raw_helplessness * (1 - prev_control)
            
        return raw_helplessness, effective_helplessness, prev_control
    
    def update_control(self, prev_control: float, 
                      cem_feedback: int) -> float:
        """
        Update control value based on CEM feedback.
        
        Args:
            prev_control: Previous control value
            cem_feedback: CEM feedback signal (0 or 1)
            
        Returns:
            new_control: Updated control value
        """
        if cem_feedback == 1:
            # CEM is active - use network to increase control
            self.mpfc_net.eval()
            with torch.no_grad():
                prev_control_tensor = torch.tensor([[prev_control]], 
                                                 dtype=torch.float32, 
                                                 device=Config.DEVICE)
                cem_feedback_tensor = torch.tensor([[float(cem_feedback)]], 
                                                 dtype=torch.float32, 
                                                 device=Config.DEVICE)
                
                new_control = self.mpfc_net(prev_control_tensor, cem_feedback_tensor)
                return new_control.item()
        else:
            # CEM is inactive - deterministic decay
            return Config.CONTROL_DECAY * prev_control
    
    def train_drn(self, batch_transitions: list, batch_returns: list):
        """
        Train the DRN network using negative return targets.
        
        Args:
            batch_transitions: List of transition sequences
            batch_returns: List of corresponding negative returns
        """
        self.drn_net.train()
        
        batch_inputs = []
        batch_targets = []
        
        # First pass: collect all sequences and find max length
        all_sequences = []
        for transitions, target_return in zip(batch_transitions, batch_returns):
            if len(transitions) > 0:
                history_tensor = self.drn_net.prepare_history_input(transitions)
                sequence = history_tensor.squeeze(0)  # Remove batch dimension
                all_sequences.append(sequence)
                
                # Compute clipped negative return
                neg_ret_mag = max(0.0, -min(0.0, target_return))
                # Update running max for normalization
                if neg_ret_mag > self.running_max_neg_return:
                    self.running_max_neg_return = neg_ret_mag
                # Normalize to [0,1]
                normalized_target = 0.0 if target_return >= 0 else min(1.0, neg_ret_mag / (self.running_max_neg_return + 1e-8))
                batch_targets.append(normalized_target)
        
        if len(all_sequences) == 0:
            return
        
        # Find maximum sequence length
        max_length = max(seq.size(0) for seq in all_sequences)
        input_size = all_sequences[0].size(1)
        
        # Pad all sequences to the same length
        padded_sequences = []
        for seq in all_sequences:
            seq_length = seq.size(0)
            if seq_length < max_length:
                # Pad with zeros
                padding = torch.zeros(max_length - seq_length, input_size, 
                                    dtype=seq.dtype, device=seq.device)
                padded_seq = torch.cat([seq, padding], dim=0)
            else:
                padded_seq = seq
            padded_sequences.append(padded_seq)
        
        # Stack padded sequences
        batch_tensor = torch.stack(padded_sequences).to(Config.DEVICE)
        targets_tensor = torch.tensor(batch_targets, dtype=torch.float32, 
                                    device=Config.DEVICE).unsqueeze(1)
        
        # Forward pass
        predictions, _ = self.drn_net(batch_tensor)
        
        # Compute loss
        loss = F.mse_loss(predictions, targets_tensor)
        
        # Backward pass
        self.drn_optimizer.zero_grad()
        loss.backward()
        self.drn_optimizer.step()
        
        return loss.item()
    
    def train_mpfc(self, batch_prev_control: list, batch_cem_feedback: list):
        """
        Train the mPFC network to respond to CEM feedback.
        
        Args:
            batch_prev_control: List of previous control values
            batch_cem_feedback: List of CEM feedback signals
        """
        self.mpfc_net.train()
        
        # Filter for only active CEM timesteps
        active_indices = [i for i, feedback in enumerate(batch_cem_feedback) 
                         if feedback == 1]
        
        if len(active_indices) == 0:
            return
        
        # Prepare batch data
        prev_control_tensor = torch.tensor(
            [[batch_prev_control[i]] for i in active_indices],
            dtype=torch.float32, device=Config.DEVICE
        )
        cem_feedback_tensor = torch.tensor(
            [[float(batch_cem_feedback[i])] for i in active_indices],
            dtype=torch.float32, device=Config.DEVICE
        )
        
        # Target is always 1.0 for active CEM timesteps
        targets = torch.ones(len(active_indices), 1, 
                           dtype=torch.float32, device=Config.DEVICE)
        
        # Forward pass
        predictions = self.mpfc_net(prev_control_tensor, cem_feedback_tensor)
        
        # Compute loss
        loss = F.mse_loss(predictions, targets)
        
        # Backward pass
        self.mpfc_optimizer.zero_grad()
        loss.backward()
        self.mpfc_optimizer.step()
        
        return loss.item()
    
    def reset_hidden_state(self):
        """Reset the GRU hidden state (e.g., at episode start)."""
        self.drn_hidden = None
