"""Simple test script for quick reproduction"""

import os
import pickle
import torch
import numpy as np
from hydra.utils import instantiate
from src.config import config
from test import test_one_case, load_data
import torch.multiprocessing as mp

# Override config for quick test
config.test_env_settings = [
    (40, 4, 0.3),   # 40x40 map with 4 agents
    (40, 8, 0.3),   # 40x40 map with 8 agents
]
config.ensemble = None  # Disable ensemble for quick test
config.use_stepinfer_method = True
config.astar_type = 2
config.active_agent_radius = 4
config.use_aep = True
config.aep_astar_type = 2
config.save_positions = True  # Save positions for visualization

def quick_test():
    """Quick test with trained model"""

    checkpoint_name = 65000

    with torch.inference_mode():
        Network = instantiate({"_target_": config.model_target, "_partial_": True})

        torch.manual_seed(config.test_seed)
        np.random.seed(config.test_seed)

        DEVICE = torch.device("cpu")
        torch.set_num_threads(1)

        network = Network()
        network.eval()
        network.to(DEVICE)

        # Load model
        model_path = os.path.join(config.save_path, str(checkpoint_name) + ".pth")
        print(f"Loading model from: {model_path}")
        state_dict = torch.load(model_path, map_location=DEVICE)
        network.load_state_dict(state_dict)
        network.eval()
        network.share_memory()

        print(f"\n========== Quick Test: {config.name}@{checkpoint_name} ==========\n")

        all_results = {}

        for case in config.test_env_settings:
            print(f"\n--- Testing: Map {case[0]}x{case[0]}, {case[1]} agents, density {case[2]} ---")

            # Load test data
            tests = load_data(case, config=config)
            print(f"Number of test instances: {len(tests)}")

            # Test on first 10 instances only for quick test
            tests = tests[:10]
            print(f"Testing on first 10 instances...")

            tests_with_config = [(test, network, config) for test in tests]

            # Use single process for simplicity
            results = []
            for i, test in enumerate(tests_with_config):
                print(f"Testing instance {i+1}/10...", end=" ")
                # Call test_one_case directly
                result = test_one_case(
                    test,
                    config.use_stepinfer_method,
                    config.astar_type,
                    config.active_agent_radius,
                    config.use_aep,
                    config.aep_astar_type
                )
                results.append(result)

                success, steps, num_comm, arrived, positions = result
                status = "[OK]" if success else "[FAIL]"
                print(f"{status}, Steps: {steps}, Arrived: {arrived}/{case[1]}")

            # Compute statistics
            success, steps, num_comm, arrived, positions = zip(*results)

            success_rate = sum(success) / len(success) * 100
            avg_steps = sum(steps) / len(steps)
            avg_comm = sum(num_comm) / len(num_comm)
            avg_arrived = sum(arrived) / len(arrived)

            print(f"\n=== Results for {case[0]}x{case[0]}, {case[1]} agents ===")
            print(f"Success Rate: {success_rate:.1f}%")
            print(f"Average Steps: {avg_steps:.1f}")
            print(f"Average Communications: {avg_comm:.1f}")
            print(f"Average Arrived Agents: {avg_arrived:.1f}/{case[1]}")

            # Save results
            all_results[case] = {
                'success': success,
                'steps': steps,
                'num_comm': num_comm,
                'arrived': arrived,
                'positions': positions,
                'tests': tests_with_config[:10]
            }

        # Save results
        os.makedirs('./results', exist_ok=True)
        result_file = f'./results/quick_test_{checkpoint_name}.pkl'
        with open(result_file, 'wb') as f:
            pickle.dump(all_results, f)
        print(f"\n[SUCCESS] Results saved to: {result_file}")

        return all_results

if __name__ == "__main__":
    results = quick_test()
