"""
Experimental framework for evaluating the Agency Circuit.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple, Any
import json
import os
from tqdm import tqdm

from environment import DeceptiveTrapEnvironment, StickyTrapEnvironment, TeleporterTrapEnvironment
from baselines import DQNAgent, DQNICMAgent
from agency_circuit import AgencyCircuit
from config import Config

class ExperimentRunner:
    """Main class for running Agency Circuit experiments."""
    
    def __init__(self, save_dir: str = "results"):
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        
        # Initialize environment
        self.env = DeceptiveTrapEnvironment()
        self.state_size = self.env.get_state_size()
        self.action_size = self.env.get_action_size()
    
    def run_experiment_1(self, num_seeds: int = Config.NUM_SEEDS) -> Dict[str, Any]:
        """
        Experiment 1: Performance in Trap Environment
        Compare Agency Circuit against baselines in terms of success rate and escape latency.
        """
        print("Running Experiment 1: Performance in Trap Environment")
        
        results = {
            'DQN': {'success_rates': [], 'escape_latencies': [], 'episode_rewards': []},
            'DQN+ICM': {'success_rates': [], 'escape_latencies': [], 'episode_rewards': []},
            'AC-DQN': {'success_rates': [], 'escape_latencies': [], 'episode_rewards': []}
        }
        
        for seed in range(num_seeds):
            print(f"Running seed {seed + 1}/{num_seeds}")
            
            # Set random seeds
            torch.manual_seed(seed)
            np.random.seed(seed)
            
            # Test each agent
            for agent_name in ['DQN', 'DQN+ICM', 'AC-DQN']:
                print(f"  Testing {agent_name}")
                
                # Create agent
                if agent_name == 'DQN':
                    agent = DQNAgent(self.state_size, self.action_size)
                elif agent_name == 'DQN+ICM':
                    agent = DQNICMAgent(self.state_size, self.action_size)
                else:  # AC-DQN
                    base_agent = DQNAgent(self.state_size, self.action_size)
                    agent = AgencyCircuit(self.state_size, self.action_size, base_agent)
                
                # Train and evaluate
                metrics = self._train_and_evaluate_agent(agent, agent_name)
                
                results[agent_name]['success_rates'].append(metrics['success_rate'])
                results[agent_name]['escape_latencies'].append(metrics['escape_latency'])
                results[agent_name]['episode_rewards'].append(metrics['episode_rewards'])
        
        # Save results
        self._save_experiment_results(results, "experiment_1_results.json")
        self._plot_experiment_1_results(results)
        
        return results

    def run_experiment_4(self) -> Dict[str, Any]:
        """
        Experiment 4: Generalization to Unseen Traps
        Train AC-DQN in the base deceptive trap, then evaluate zero-shot on
        StickyTrap and TeleporterTrap without further training.
        """
        print("Running Experiment 4: Generalization to Unseen Traps")

        # Train AC-DQN on base environment
        base_agent = DQNAgent(self.state_size, self.action_size)
        ac_agent = AgencyCircuit(self.state_size, self.action_size, base_agent)
        print("Training AC-DQN on base environment...")
        self._train_agent(ac_agent, steps=Config.TRAINING_STEPS, verbose=False)

        # Helper to evaluate on a provided environment class
        def evaluate_on_env(env_cls):
            env = env_cls()
            success_count = 0
            episode_rewards = []
            for ep in range(Config.EVALUATION_EPISODES):
                state = env.reset()
                total_reward = 0.0
                ac_agent.reset_episode()
                for step in range(Config.MAX_EPISODE_STEPS):
                    action, _ = ac_agent.select_action(state, training=False)
                    next_state, reward, done, info = env.step(action)
                    total_reward += reward
                    state = next_state
                    if done:
                        if info.get('reached_goal', False):
                            success_count += 1
                        break
                episode_rewards.append(total_reward)
            return {
                'success_rate': success_count / Config.EVALUATION_EPISODES,
                'avg_reward': float(np.mean(episode_rewards)) if episode_rewards else 0.0
            }

        # Evaluate on Sticky and Teleporter traps
        sticky_results = evaluate_on_env(StickyTrapEnvironment)
        teleporter_results = evaluate_on_env(TeleporterTrapEnvironment)

        results = {
            'StickyTrap': sticky_results,
            'TeleporterTrap': teleporter_results
        }

        # Save results
        self._save_experiment_results(results, "experiment_4_generalization.json")

        return results
    
    def run_experiment_2(self, agent_type: str = 'AC-DQN') -> Dict[str, Any]:
        """
        Experiment 2: Internal State Dynamics
        Visualize the evolution of internal variables during a trap-and-escape episode.
        """
        print("Running Experiment 2: Internal State Dynamics")
        
        if agent_type != 'AC-DQN':
            print("Experiment 2 only applies to AC-DQN agent")
            return {}
        
        # Create and train AC-DQN agent
        base_agent = DQNAgent(self.state_size, self.action_size)
        agent = AgencyCircuit(self.state_size, self.action_size, base_agent)
        
        # Train agent first
        print("Training agent...")
        self._train_agent(agent, steps=50000, verbose=False)
        
        # Run episode with detailed tracking
        print("Running diagnostic episode...")
        internal_states = self._run_diagnostic_episode(agent)
        
        # Plot internal state dynamics
        self._plot_internal_dynamics(internal_states)
        
        # Save data
        with open(os.path.join(self.save_dir, "experiment_2_dynamics.json"), 'w') as f:
            json.dump(internal_states, f, indent=2)
        
        return internal_states
    
    def run_experiment_3(self, thresholds: List[float] = Config.SENSITIVITY_THRESHOLDS) -> Dict[str, Any]:
        """
        Experiment 3: Hyperparameter Sensitivity
        Evaluate sensitivity to helplessness threshold parameter.
        """
        print("Running Experiment 3: Hyperparameter Sensitivity")
        
        results = {'thresholds': thresholds, 'success_rates': [], 'std_devs': []}
        
        for threshold in thresholds:
            print(f"Testing threshold: {threshold}")
            
            seed_results = []
            
            for seed in range(Config.NUM_SEEDS):
                # Set random seeds
                torch.manual_seed(seed)
                np.random.seed(seed)
                
                # Create agent with specific threshold
                base_agent = DQNAgent(self.state_size, self.action_size)
                agent = AgencyCircuit(self.state_size, self.action_size, base_agent)
                agent.symbolic_reasoner.threshold = threshold
                
                # Train and evaluate
                metrics = self._train_and_evaluate_agent(agent, f'AC-DQN-{threshold}')
                seed_results.append(metrics['success_rate'])
            
            # Store results
            results['success_rates'].append(np.mean(seed_results))
            results['std_devs'].append(np.std(seed_results))
        
        # Save and plot results
        self._save_experiment_results(results, "experiment_3_sensitivity.json")
        self._plot_sensitivity_analysis(results)
        
        return results
    
    def _train_and_evaluate_agent(self, agent, agent_name: str) -> Dict[str, float]:
        """Train an agent and evaluate its performance."""
        
        # Training phase
        print(f"    Training {agent_name}...")
        training_rewards = self._train_agent(agent, Config.TRAINING_STEPS)
        
        # Evaluation phase
        print(f"    Evaluating {agent_name}...")
        success_count = 0
        escape_latencies = []
        episode_rewards = []
        
        for episode in range(Config.EVALUATION_EPISODES):
            state = self.env.reset()
            total_reward = 0
            steps_in_trap = 0
            entered_trap = False
            
            for step in range(Config.MAX_EPISODE_STEPS):
                # Select action
                if hasattr(agent, 'select_action'):
                    if isinstance(agent, AgencyCircuit):
                        action, _ = agent.select_action(state, training=False)
                    else:
                        action = agent.select_action(state, training=False)
                else:
                    action = agent.select_action(state, training=False)
                
                # Take step
                next_state, reward, done, info = self.env.step(action)
                total_reward += reward
                
                # Track trap dynamics
                if info['in_trap']:
                    if not entered_trap:
                        entered_trap = True
                    steps_in_trap += 1
                elif entered_trap and steps_in_trap > 0:
                    # Escaped from trap
                    escape_latencies.append(steps_in_trap)
                    steps_in_trap = 0
                    entered_trap = False
                
                state = next_state
                
                if done:
                    if info.get('reached_goal', False):
                        success_count += 1
                    break
            
            episode_rewards.append(total_reward)
        
        # Calculate metrics
        success_rate = success_count / Config.EVALUATION_EPISODES
        avg_escape_latency = np.mean(escape_latencies) if escape_latencies else float('inf')
        
        return {
            'success_rate': success_rate,
            'escape_latency': avg_escape_latency,
            'episode_rewards': episode_rewards
        }
    
    def _train_agent(self, agent, steps: int, verbose: bool = True) -> List[float]:
        """Train an agent for specified number of steps."""
        episode_rewards = []
        current_episode_reward = 0
        state = self.env.reset()
        
        if hasattr(agent, 'reset_episode'):
            agent.reset_episode()
        
        progress_bar = tqdm(range(steps), disable=not verbose)
        
        for step in progress_bar:
            # Select action
            if isinstance(agent, AgencyCircuit):
                action, _ = agent.select_action(state, training=True)
            else:
                action = agent.select_action(state, training=True)
            
            # Take step
            next_state, reward, done, info = self.env.step(action)
            current_episode_reward += reward
            
            # Store transition
            agent.store_transition(state, action, reward, next_state, done)
            
            # Train
            if step > 1000:  # Start training after some experience
                agent.train()
            
            state = next_state
            
            if done:
                episode_rewards.append(current_episode_reward)
                current_episode_reward = 0
                state = self.env.reset()
                
                if hasattr(agent, 'reset_episode'):
                    agent.reset_episode()
                
                # Update progress bar
                if verbose and len(episode_rewards) > 0:
                    avg_reward = np.mean(episode_rewards[-10:])
                    progress_bar.set_description(f"Avg Reward: {avg_reward:.2f}")
        
        return episode_rewards
    
    def _run_diagnostic_episode(self, agent: AgencyCircuit) -> Dict[str, List]:
        """Run a single episode with detailed internal state tracking."""
        state = self.env.reset()
        agent.reset_episode()
        
        # Tracking variables
        states = []
        actions = []
        rewards = []
        raw_helplessness = []
        effective_helplessness = []
        control_values = []
        cem_activations = []
        in_trap = []
        
        for step in range(Config.MAX_EPISODE_STEPS):
            # Record current state
            states.append(self.env.agent_pos)
            
            # Select action and get internal state
            action, info = agent.select_action(state, training=False)
            actions.append(action)
            
            # Record internal variables
            raw_helplessness.append(info['raw_helplessness'])
            effective_helplessness.append(info['effective_helplessness'])
            control_values.append(info['control_value'])
            cem_activations.append(1 if info['cem_active'] else 0)
            
            # Take step
            next_state, reward, done, env_info = self.env.step(action)
            rewards.append(reward)
            in_trap.append(1 if env_info['in_trap'] else 0)
            
            state = next_state
            
            if done:
                break
        
        return {
            'states': states,
            'actions': actions,
            'rewards': rewards,
            'raw_helplessness': raw_helplessness,
            'effective_helplessness': effective_helplessness,
            'control_values': control_values,
            'cem_activations': cem_activations,
            'in_trap': in_trap,
            'reached_goal': env_info.get('reached_goal', False)
        }
    
    def _plot_experiment_1_results(self, results: Dict[str, Any]):
        """Plot results from Experiment 1."""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        agents = list(results.keys())
        
        # Success rates
        success_means = [np.mean(results[agent]['success_rates']) for agent in agents]
        success_stds = [np.std(results[agent]['success_rates']) for agent in agents]
        
        ax1.bar(agents, success_means, yerr=success_stds, capsize=5)
        ax1.set_ylabel('Success Rate')
        ax1.set_title('Success Rate Comparison')
        ax1.set_ylim(0, 1)
        
        # Escape latencies (filter out infinite values)
        escape_means = []
        escape_stds = []
        
        for agent in agents:
            latencies = results[agent]['escape_latencies']
            finite_latencies = [l for l in latencies if l != float('inf')]
            if finite_latencies:
                escape_means.append(np.mean(finite_latencies))
                escape_stds.append(np.std(finite_latencies))
            else:
                escape_means.append(0)
                escape_stds.append(0)
        
        ax2.bar(agents, escape_means, yerr=escape_stds, capsize=5)
        ax2.set_ylabel('Average Escape Latency (steps)')
        ax2.set_title('Escape Latency Comparison')
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, 'experiment_1_results.png'), dpi=300)
        plt.close()
    
    def _plot_internal_dynamics(self, dynamics: Dict[str, List]):
        """Plot internal state dynamics from Experiment 2."""
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        
        steps = range(len(dynamics['raw_helplessness']))
        
        # Raw helplessness
        axes[0, 0].plot(steps, dynamics['raw_helplessness'], 'r-', label='Raw Helplessness')
        axes[0, 0].fill_between(steps, 0, dynamics['in_trap'], alpha=0.3, color='gray', label='In Trap')
        axes[0, 0].set_ylabel('Raw Helplessness')
        axes[0, 0].set_title('Raw Helplessness Over Time')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # Control value
        axes[0, 1].plot(steps, dynamics['control_values'], 'b-', label='Control Value')
        axes[0, 1].fill_between(steps, 0, dynamics['cem_activations'], alpha=0.3, color='orange', label='CEM Active')
        axes[0, 1].set_ylabel('Control Value')
        axes[0, 1].set_title('Control Value Over Time')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # Effective helplessness
        axes[1, 0].plot(steps, dynamics['effective_helplessness'], 'g-', label='Effective Helplessness')
        axes[1, 0].axhline(y=Config.HELPLESSNESS_THRESHOLD, color='r', linestyle='--', label='Threshold')
        axes[1, 0].fill_between(steps, 0, dynamics['in_trap'], alpha=0.3, color='gray', label='In Trap')
        axes[1, 0].set_ylabel('Effective Helplessness')
        axes[1, 0].set_xlabel('Time Step')
        axes[1, 0].set_title('Effective Helplessness Over Time')
        axes[1, 0].legend()
        axes[1, 0].grid(True)
        
        # Rewards
        axes[1, 1].plot(steps, dynamics['rewards'], 'purple', label='Reward')
        axes[1, 1].fill_between(steps, 0, dynamics['in_trap'], alpha=0.3, color='gray', label='In Trap')
        axes[1, 1].set_ylabel('Reward')
        axes[1, 1].set_xlabel('Time Step')
        axes[1, 1].set_title('Rewards Over Time')
        axes[1, 1].legend()
        axes[1, 1].grid(True)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, 'experiment_2_dynamics.png'), dpi=300)
        plt.close()
    
    def _plot_sensitivity_analysis(self, results: Dict[str, Any]):
        """Plot sensitivity analysis from Experiment 3."""
        plt.figure(figsize=(10, 6))
        
        thresholds = results['thresholds']
        success_rates = results['success_rates']
        std_devs = results['std_devs']
        
        plt.errorbar(thresholds, success_rates, yerr=std_devs, 
                    marker='o', capsize=5, capthick=2, linewidth=2)
        plt.xlabel('Helplessness Threshold (θ_h)')
        plt.ylabel('Success Rate')
        plt.title('Sensitivity to Helplessness Threshold')
        plt.grid(True, alpha=0.3)
        plt.ylim(0, 1)
        
        # Highlight optimal threshold
        optimal_idx = np.argmax(success_rates)
        optimal_threshold = thresholds[optimal_idx]
        plt.axvline(x=optimal_threshold, color='r', linestyle='--', 
                   label=f'Optimal: θ_h = {optimal_threshold}')
        plt.legend()
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, 'experiment_3_sensitivity.png'), dpi=300)
        plt.close()
    
    def _save_experiment_results(self, results: Dict[str, Any], filename: str):
        """Save experiment results to JSON file."""
        # Convert numpy arrays to lists for JSON serialization
        def convert_numpy(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, dict):
                return {key: convert_numpy(value) for key, value in obj.items()}
            elif isinstance(obj, list):
                return [convert_numpy(item) for item in obj]
            else:
                return obj
        
        serializable_results = convert_numpy(results)
        
        with open(os.path.join(self.save_dir, filename), 'w') as f:
            json.dump(serializable_results, f, indent=2)


def main():
    """Run all experiments."""
    print("Starting Agency Circuit Experiments")
    print("=" * 50)
    
    runner = ExperimentRunner()
    
    # Run Experiment 1
    exp1_results = runner.run_experiment_1()
    print("\nExperiment 1 completed!")
    
    # Run Experiment 2
    exp2_results = runner.run_experiment_2()
    print("\nExperiment 2 completed!")
    
    # Run Experiment 3
    exp3_results = runner.run_experiment_3()
    print("\nExperiment 3 completed!")
    
    print("\nAll experiments completed! Results saved in 'results' directory.")


if __name__ == "__main__":
    main()
