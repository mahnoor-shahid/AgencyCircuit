"""
Main entry point for the Agency Circuit project.
Provides a simple interface to run individual experiments or the complete suite.
"""

import argparse
import sys
import os

# Add current directory to path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from experiments import ExperimentRunner
from environment import DeceptiveTrapEnvironment
from baselines import DQNAgent, DQNICMAgent
from agency_circuit import AgencyCircuit
from config import Config

def run_single_experiment(exp_num: int, save_dir: str = "results"):
    """Run a single experiment by number."""
    runner = ExperimentRunner(save_dir)
    
    if exp_num == 1:
        print("Running Experiment 1: Performance in Trap Environment")
        results = runner.run_experiment_1()
        print(f"Results saved to {save_dir}/experiment_1_results.json")
        
        # Print summary
        for agent in results:
            success_rate = sum(results[agent]['success_rates']) / len(results[agent]['success_rates'])
            print(f"{agent}: Average Success Rate = {success_rate:.3f}")
            
    elif exp_num == 2:
        print("Running Experiment 2: Internal State Dynamics")
        results = runner.run_experiment_2()
        print(f"Results saved to {save_dir}/experiment_2_dynamics.json")
        print("Internal dynamics plot saved to experiment_2_dynamics.png")
        
    elif exp_num == 3:
        print("Running Experiment 3: Hyperparameter Sensitivity")
        results = runner.run_experiment_3()
        print(f"Results saved to {save_dir}/experiment_3_sensitivity.json")
        
        # Print optimal threshold
        optimal_idx = max(range(len(results['success_rates'])), 
                         key=lambda i: results['success_rates'][i])
        optimal_threshold = results['thresholds'][optimal_idx]
        optimal_success = results['success_rates'][optimal_idx]
        print(f"Optimal threshold: {optimal_threshold} (Success Rate: {optimal_success:.3f})")
        
    else:
        print(f"Invalid experiment number: {exp_num}. Choose 1, 2, or 3.")

def run_all_experiments(save_dir: str = "results"):
    """Run all three experiments."""
    print("Running complete Agency Circuit experimental suite")
    print("=" * 60)
    
    runner = ExperimentRunner(save_dir)
    
    # Experiment 1
    print("\n" + "=" * 20 + " EXPERIMENT 1 " + "=" * 20)
    exp1_results = runner.run_experiment_1()
    
    # Experiment 2
    print("\n" + "=" * 20 + " EXPERIMENT 2 " + "=" * 20)
    exp2_results = runner.run_experiment_2()
    
    # Experiment 3
    print("\n" + "=" * 20 + " EXPERIMENT 3 " + "=" * 20)
    exp3_results = runner.run_experiment_3()
    
    # Experiment 4
    print("\n" + "=" * 20 + " EXPERIMENT 4 " + "=" * 20)
    exp4_results = runner.run_experiment_4()
    
    print("\n" + "=" * 60)
    print("All experiments completed successfully!")
    print(f"Results and plots saved in '{save_dir}' directory")

def demo_environment():
    """Demonstrate the deceptive trap environment."""
    print("Demonstrating the Deceptive Trap Environment")
    print("=" * 50)
    
    env = DeceptiveTrapEnvironment()
    state = env.reset()
    
    print("Initial environment:")
    print(env.render())
    print(f"Agent position: {env.agent_pos}")
    print(f"Goal position: {env.goal_pos}")
    print(f"Trap zone: {env.trap_zone}")
    
    # Take a few random actions
    print("\nTaking 10 random actions:")
    for step in range(10):
        action = env.action_map[step % 4]  # Cycle through actions
        next_state, reward, done, info = env.step(list(env.action_map.keys())[step % 4])
        
        print(f"Step {step + 1}: Action={list(env.action_map.keys())[step % 4]}, "
              f"Reward={reward:.3f}, In trap={info['in_trap']}, "
              f"Position={env.agent_pos}")
        
        if done:
            print("Episode ended!")
            break
    
    print("\nFinal environment:")
    print(env.render())

def demo_agents():
    """Demonstrate different agent types."""
    print("Demonstrating Agent Types")
    print("=" * 30)
    
    env = DeceptiveTrapEnvironment()
    state_size = env.get_state_size()
    action_size = env.get_action_size()
    
    # Create agents
    dqn_agent = DQNAgent(state_size, action_size)
    icm_agent = DQNICMAgent(state_size, action_size)
    ac_agent = AgencyCircuit(state_size, action_size, DQNAgent(state_size, action_size))
    
    print(f"Created agents:")
    print(f"- DQN Agent: {type(dqn_agent).__name__}")
    print(f"- DQN+ICM Agent: {type(icm_agent).__name__}")
    print(f"- Agency Circuit Agent: {type(ac_agent).__name__}")
    
    # Test action selection
    state = env.reset()
    print(f"\nTesting action selection on initial state:")
    
    dqn_action = dqn_agent.select_action(state, training=False)
    icm_action = icm_agent.select_action(state, training=False)
    ac_action, ac_info = ac_agent.select_action(state, training=False)
    
    print(f"DQN action: {dqn_action}")
    print(f"ICM action: {icm_action}")
    print(f"AC action: {ac_action}")
    print(f"AC internal state: {ac_info}")

def main():
    """Main function with command line interface."""
    parser = argparse.ArgumentParser(description="Agency Circuit Experiments")
    parser.add_argument("--experiment", "-e", type=int, choices=[1, 2, 3, 4], 
                       help="Run specific experiment (1, 2, or 3)")
    parser.add_argument("--all", "-a", action="store_true", 
                       help="Run all experiments")
    parser.add_argument("--demo-env", action="store_true", 
                       help="Demonstrate the environment")
    parser.add_argument("--demo-agents", action="store_true", 
                       help="Demonstrate the agents")
    parser.add_argument("--save-dir", "-s", type=str, default="results", 
                       help="Directory to save results")
    
    args = parser.parse_args()
    
    if args.demo_env:
        demo_environment()
    elif args.demo_agents:
        demo_agents()
    elif args.experiment:
        run_single_experiment(args.experiment, args.save_dir)
    elif args.all:
        run_all_experiments(args.save_dir)
    else:
        print("Agency Circuit Implementation")
        print("=" * 40)
        print("Usage options:")
        print("  --experiment 1    Run Experiment 1 (Performance)")
        print("  --experiment 2    Run Experiment 2 (Internal Dynamics)")
        print("  --experiment 3    Run Experiment 3 (Sensitivity)")
        print("  --all             Run all experiments")
        print("  --demo-env        Demonstrate environment")
        print("  --demo-agents     Demonstrate agents")
        print("  --help            Show this help message")
        print("\nExample: python main.py --experiment 1")
        print("Example: python main.py --all")

if __name__ == "__main__":
    main()
