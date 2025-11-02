"""Visualize MAPF results - Improved version for report"""

import pickle
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import os

# Set publication-quality plot settings
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.size'] = 10
plt.rcParams['font.family'] = 'serif'
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['xtick.labelsize'] = 9
plt.rcParams['ytick.labelsize'] = 9
plt.rcParams['legend.fontsize'] = 9

def visualize_single_case(map_grid, positions, goals, save_path=None, instance_id=0):
    """
    Visualize a single MAPF case showing agent trajectories

    Args:
        map_grid: 2D numpy array, 1 for obstacle, 0 for free
        positions: numpy array of shape (timesteps, num_agents, 2)
        goals: numpy array of shape (num_agents, 2)
        save_path: path to save the figure
        instance_id: instance number for title
    """
    num_agents = positions.shape[1]
    num_steps = positions.shape[0]

    # Create figure with better layout
    fig = plt.figure(figsize=(18, 6))

    # Left plot: Full trajectories
    ax1 = plt.subplot(1, 3, 1)
    ax1.imshow(map_grid, cmap='Greys', origin='lower', alpha=0.3)
    ax1.set_title(f'Complete Paths\n({num_agents} agents, {num_steps} steps)', fontsize=12, weight='bold')
    ax1.set_xlabel('X Coordinate')
    ax1.set_ylabel('Y Coordinate')

    # Plot trajectories with different colors
    colors = plt.cm.tab10(np.arange(num_agents) % 10)

    for agent_id in range(num_agents):
        agent_path = positions[:, agent_id, :]
        ax1.plot(agent_path[:, 1], agent_path[:, 0],
                color=colors[agent_id], linewidth=2.5, alpha=0.8,
                label=f'Agent {agent_id}')

        # Mark start position with circle
        ax1.plot(agent_path[0, 1], agent_path[0, 0],
                'o', color=colors[agent_id], markersize=12,
                markeredgecolor='black', markeredgewidth=2, zorder=10)

        # Mark goal position with star
        ax1.plot(goals[agent_id, 1], goals[agent_id, 0],
                '*', color=colors[agent_id], markersize=18,
                markeredgecolor='black', markeredgewidth=1.5, zorder=10)

    ax1.legend(loc='best', framealpha=0.9, edgecolor='black')
    ax1.grid(True, alpha=0.2, linestyle='--')
    ax1.set_aspect('equal')

    # Middle plot: Initial state
    ax2 = plt.subplot(1, 3, 2)
    ax2.imshow(map_grid, cmap='Greys', origin='lower', alpha=0.3)
    ax2.set_title('Initial State (Step 0)', fontsize=12, weight='bold')
    ax2.set_xlabel('X Coordinate')
    ax2.set_ylabel('Y Coordinate')

    for agent_id in range(num_agents):
        pos = positions[0, agent_id, :]
        # Agent position
        ax2.plot(pos[1], pos[0], 'o', color=colors[agent_id],
                markersize=12, markeredgecolor='black', markeredgewidth=2, zorder=10)
        ax2.text(pos[1], pos[0], str(agent_id),
                ha='center', va='center', fontsize=9, color='white', weight='bold')

        # Goal position
        ax2.plot(goals[agent_id, 1], goals[agent_id, 0],
                '*', color=colors[agent_id], markersize=18,
                markeredgecolor='black', markeredgewidth=1.5, zorder=10)
        ax2.text(goals[agent_id, 1], goals[agent_id, 0] - 1.5, f'G{agent_id}',
                ha='center', va='top', fontsize=8, weight='bold')

    ax2.grid(True, alpha=0.2, linestyle='--')
    ax2.set_aspect('equal')

    # Right plot: Final state
    ax3 = plt.subplot(1, 3, 3)
    ax3.imshow(map_grid, cmap='Greys', origin='lower', alpha=0.3)
    ax3.set_title(f'Final State (Step {num_steps-1})', fontsize=12, weight='bold')
    ax3.set_xlabel('X Coordinate')
    ax3.set_ylabel('Y Coordinate')

    for agent_id in range(num_agents):
        pos = positions[-1, agent_id, :]
        # Agent position
        ax3.plot(pos[1], pos[0], 'o', color=colors[agent_id],
                markersize=12, markeredgecolor='black', markeredgewidth=2, zorder=10)
        ax3.text(pos[1], pos[0], str(agent_id),
                ha='center', va='center', fontsize=9, color='white', weight='bold')

        # Goal position
        ax3.plot(goals[agent_id, 1], goals[agent_id, 0],
                '*', color=colors[agent_id], markersize=18,
                markeredgecolor='black', markeredgewidth=1.5, zorder=10)

    ax3.grid(True, alpha=0.2, linestyle='--')
    ax3.set_aspect('equal')

    plt.suptitle(f'EPH MAPF Result - Instance {instance_id}',
                fontsize=14, weight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"Saved visualization to: {save_path}")

    return fig

def visualize_timesteps(map_grid, positions, goals, save_path=None, instance_id=0):
    """
    Visualize key timesteps in a single figure
    """
    num_agents = positions.shape[1]
    num_steps = positions.shape[0]

    # Select 6 key timesteps
    timesteps = [0, num_steps//5, 2*num_steps//5, 3*num_steps//5, 4*num_steps//5, num_steps-1]

    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()

    colors = plt.cm.tab10(np.arange(num_agents) % 10)

    for idx, t in enumerate(timesteps):
        ax = axes[idx]
        ax.imshow(map_grid, cmap='Greys', origin='lower', alpha=0.3)
        ax.set_title(f'Step {t}', fontsize=11, weight='bold')
        ax.set_xlabel('X')
        ax.set_ylabel('Y')

        # Draw paths up to this timestep
        for agent_id in range(num_agents):
            path = positions[:t+1, agent_id, :]
            if len(path) > 1:
                ax.plot(path[:, 1], path[:, 0],
                       color=colors[agent_id], linewidth=1.5, alpha=0.6)

            # Current position
            pos = positions[t, agent_id, :]
            ax.plot(pos[1], pos[0], 'o', color=colors[agent_id],
                   markersize=10, markeredgecolor='black', markeredgewidth=1.5)
            ax.text(pos[1], pos[0], str(agent_id),
                   ha='center', va='center', fontsize=8, color='white', weight='bold')

            # Goal
            ax.plot(goals[agent_id, 1], goals[agent_id, 0],
                   '*', color=colors[agent_id], markersize=14,
                   markeredgecolor='black', markeredgewidth=1)

        ax.grid(True, alpha=0.2, linestyle='--')
        ax.set_aspect('equal')

    plt.suptitle(f'EPH MAPF Evolution - Instance {instance_id}',
                fontsize=14, weight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.97])

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"Saved timesteps visualization to: {save_path}")

    plt.close()

def generate_summary_plots(result_file):
    """Generate improved summary statistics plots"""

    with open(result_file, 'rb') as f:
        all_results = pickle.load(f)

    # Extract statistics
    cases = []
    success_rates = []
    avg_steps = []
    avg_comms = []

    for case_config, case_data in all_results.items():
        map_size, num_agents, density = case_config
        cases.append(f"{num_agents}")

        success_rate = sum(case_data['success']) / len(case_data['success']) * 100
        avg_step = sum(case_data['steps']) / len(case_data['steps'])
        avg_comm = sum(case_data['num_comm']) / len(case_data['num_comm'])

        success_rates.append(success_rate)
        avg_steps.append(avg_step)
        avg_comms.append(avg_comm)

    # Create improved plots
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    x_pos = np.arange(len(cases))

    # Success rate
    bars1 = axes[0].bar(x_pos, success_rates, color='#2ecc71', alpha=0.8, edgecolor='black', linewidth=1.5)
    axes[0].set_ylabel('Success Rate (%)', fontsize=11, weight='bold')
    axes[0].set_xlabel('Number of Agents', fontsize=11, weight='bold')
    axes[0].set_title('Success Rate by Configuration', fontsize=12, weight='bold')
    axes[0].set_ylim([0, 110])
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(cases)
    axes[0].grid(True, alpha=0.3, axis='y', linestyle='--')
    axes[0].axhline(y=100, color='red', linestyle='--', alpha=0.5, linewidth=1)
    for i, (bar, v) in enumerate(zip(bars1, success_rates)):
        height = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width()/2., height + 1,
                    f'{v:.1f}%', ha='center', va='bottom', fontsize=10, weight='bold')

    # Average steps
    bars2 = axes[1].bar(x_pos, avg_steps, color='#3498db', alpha=0.8, edgecolor='black', linewidth=1.5)
    axes[1].set_ylabel('Average Steps', fontsize=11, weight='bold')
    axes[1].set_xlabel('Number of Agents', fontsize=11, weight='bold')
    axes[1].set_title('Average Path Length by Configuration', fontsize=12, weight='bold')
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(cases)
    axes[1].grid(True, alpha=0.3, axis='y', linestyle='--')
    for i, (bar, v) in enumerate(zip(bars2, avg_steps)):
        height = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width()/2., height + 0.5,
                    f'{v:.1f}', ha='center', va='bottom', fontsize=10, weight='bold')

    # Average communications
    bars3 = axes[2].bar(x_pos, avg_comms, color='#e74c3c', alpha=0.8, edgecolor='black', linewidth=1.5)
    axes[2].set_ylabel('Average Communications', fontsize=11, weight='bold')
    axes[2].set_xlabel('Number of Agents', fontsize=11, weight='bold')
    axes[2].set_title('Communication Overhead by Configuration', fontsize=12, weight='bold')
    axes[2].set_xticks(x_pos)
    axes[2].set_xticklabels(cases)
    axes[2].grid(True, alpha=0.3, axis='y', linestyle='--')
    for i, (bar, v) in enumerate(zip(bars3, avg_comms)):
        height = bar.get_height()
        axes[2].text(bar.get_x() + bar.get_width()/2., height + 0.2,
                    f'{v:.1f}', ha='center', va='bottom', fontsize=10, weight='bold')

    plt.suptitle('EPH Performance Summary', fontsize=14, weight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    save_path = './visualizations/summary_statistics.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"\nSaved summary statistics to: {save_path}")
    plt.close()

def visualize_test_results(result_file):
    """Load and visualize test results"""

    with open(result_file, 'rb') as f:
        all_results = pickle.load(f)

    print(f"Loaded results from: {result_file}")
    print(f"Number of test cases: {len(all_results)}")

    # Create output directory
    os.makedirs('./visualizations', exist_ok=True)

    # Visualize first successful case from each configuration
    for case_config, case_data in all_results.items():
        map_size, num_agents, density = case_config

        print(f"\nProcessing case: {map_size}x{map_size}, {num_agents} agents, density {density}")

        # Find first successful test
        success_list = case_data['success']
        positions_list = case_data['positions']
        tests_list = case_data['tests']

        for idx, (is_success, positions, test) in enumerate(zip(success_list, positions_list, tests_list)):
            if is_success and idx < 3:  # Generate for first 3 successful instances
                # Extract map and goals
                map_grid = test[0][0]
                start_pos = test[0][1]
                goals = test[0][2]

                # Create main visualization
                save_path = f'./visualizations/case_{map_size}x{map_size}_{num_agents}agents_instance{idx}.png'
                visualize_single_case(map_grid, positions, goals, save_path, instance_id=idx)
                plt.close()

                # Create timesteps visualization for first instance
                if idx == 0:
                    timesteps_path = f'./visualizations/timesteps_{map_size}x{map_size}_{num_agents}agents.png'
                    visualize_timesteps(map_grid, positions, goals, timesteps_path, instance_id=idx)

    print("\n=== Visualization Complete ===")
    print("Check ./visualizations/ folder for results")

if __name__ == "__main__":
    result_file = './results/quick_test_65000.pkl'

    print("=== Generating High-Quality Visualizations for Report ===\n")
    visualize_test_results(result_file)
    generate_summary_plots(result_file)
    print("\n=== All visualizations generated successfully ===")
