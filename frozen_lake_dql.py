import gymnasium as gym  # Import Gymnasium for training environments
import numpy as np  # Import NumPy for numerical computations
import matplotlib.pyplot as plt  # Import Matplotlib for plotting results
from collections import deque  # Import deque for experience replay memory
import random  # Import random for epsilon-greedy exploration
import torch  # Import PyTorch for neural network building and training
from torch import nn  # Import nn base class for defining neural networks
import torch.nn.functional as F  # Import useful PyTorch functions (e.g., ReLU)


# Define model
class DQN(nn.Module):  # Definition of a class for the DQN neural network
    def __init__(self, in_states, h1_nodes, out_actions):  # Initialize with input states, hidden nodes, and output actions
        super().__init__()  # Call base class initializer
        self.fc1 = nn.Linear(in_states, h1_nodes)  # Fully connected layer 1 (input -> hidden)
        self.fc2 = nn.Linear(h1_nodes, h1_nodes)  # Fully connected layer 2 (hidden -> hidden)
        self.out = nn.Linear(h1_nodes, out_actions)  # Output layer (hidden -> actions)

    def forward(self, x):  # Pass input through network layers
        x = F.relu(self.fc1(x))  # Apply ReLU after first layer
        x = F.relu(self.fc2(x))  # Apply ReLU after second layer
        x = self.out(x)  # Apply output layer
        return x  # Return Q-values


# Define memory for Experience Replay
class ReplayMemory:
    def __init__(self, maxlen):  # Initialize with maximum memory size
        self.memory = deque(maxlen=maxlen)  # Use deque to manage replay memory

    def append(self, transition):  # Add a transition to memory
        self.memory.append(transition)  # Add (state, action, next_state, reward, done)

    def sample(self, sample_size):  # Sample a mini-batch from memory
        return random.sample(self.memory, sample_size)  # Return random transitions

    def __len__(self):  # Return current memory size
        return len(self.memory)


# FrozenLake Deep Q-Learning with Path Optimization
class FrozenLakeDQL_Optimized:
    # Hyperparameters for training and optimization
    learning_rate_a = 0.001         # Learning rate (alpha)
    discount_factor_g = 0.95        # Discount factor (gamma)
    network_sync_rate = 10          # Number of steps before syncing target network
    replay_memory_size = 10000      # Replay memory size
    mini_batch_size = 32            # Mini-batch size
    penalty_per_step = -0.2         # Step penalty
    final_reward = 100              # Reward for reaching the goal
    penaltyWole = -100              # Penalty for falling into a hole

    loss_fn = nn.MSELoss()          # Loss function (mean squared error)
    optimizer = None                # Optimizer (initialized later)

    ACTIONS = ['L', 'D', 'R', 'U']  # List of possible actions (for display)


    def train(self, episodes, render=False, is_slippery=False):
        # Create FrozenLake environment
        env = gym.make('FrozenLake-v1', map_name="4x4", is_slippery=is_slippery,
                       render_mode='human' if render else None)
        num_states = env.observation_space.n  # Number of environment states
        num_actions = env.action_space.n  # Number of possible actions

        epsilon = 1.0  # Initialize epsilon to 1 (full exploration)
        memory = ReplayMemory(self.replay_memory_size)  # Initialize replay memory

        # Create policy and target networks
        policy_dqn = DQN(in_states=num_states, h1_nodes=128, out_actions=num_actions)  # Policy network
        target_dqn = DQN(in_states=num_states, h1_nodes=128, out_actions=num_actions)  # Target network
        target_dqn.load_state_dict(policy_dqn.state_dict())  # Initial synchronization

        self.optimizer = torch.optim.Adam(policy_dqn.parameters(), lr=self.learning_rate_a)  # Adam optimizer

        rewards_per_episode = np.zeros(episodes)  # Array to track reward per episode
        epsilon_history = []  # Track epsilon values over training
        step_count = 0  # Step counter

        for i in range(episodes):  # Training loop
            state = env.reset()[0]  # Reset environment
            terminated = False
            truncated = False
            episode_reward = 0  # Reward for this episode

            while not terminated and not truncated:  # Until episode ends
                # Select action using epsilon-greedy
                if random.random() < epsilon:
                    action = env.action_space.sample()  # Exploration
                else:
                    with torch.no_grad():  # Exploitation
                        action = policy_dqn(self.state_to_dqn_input(state, num_states)).argmax().item()

                # Execute action
                new_state, reward, terminated, truncated, _ = env.step(action)

                # Adjust reward depending on outcome
                if terminated:
                    if reward == 1:  # Agent reached the goal
                        reward = self.final_reward
                    else:  # Agent fell into a hole
                        reward = self.penaltyWole
                else:
                    reward += self.penalty_per_step  # Step penalty

                # Save experience to memory
                memory.append((state, action, new_state, reward, terminated))
                state = new_state  # Update state
                episode_reward += reward  # Update episode reward
                step_count += 1  # Increment step counter

            rewards_per_episode[i] = episode_reward  # Save episode reward

            if len(memory) > self.mini_batch_size:  # If memory has enough samples
                mini_batch = memory.sample(self.mini_batch_size)  # Sample mini-batch
                loss = self.optimize(mini_batch, policy_dqn, target_dqn)  # Optimize model

                if step_count > self.network_sync_rate:  # Sync target network
                    target_dqn.load_state_dict(policy_dqn.state_dict())
                    step_count = 0

            # Decrease epsilon over time
            epsilon = max(0.01, epsilon - 1 / episodes)
            epsilon_history.append(epsilon)

            if (i + 1) % 100 == 0:  # Print every 100 episodes
                print(f"Episode {i + 1}/{episodes} - Reward: {episode_reward:.2f}, Epsilon: {epsilon:.4f}")

        env.close()  # Close environment after training
        torch.save(policy_dqn.state_dict(), "Model/frozen_lake_dql_optimized.pt")  # Save model

        self.plot_results(rewards_per_episode, epsilon_history)  # Plot results

    def optimize(self, mini_batch, policy_dqn, target_dqn):
        num_states = policy_dqn.fc1.in_features  # Input size for network
        current_q_list = []  # Current Q-values list
        target_q_list = []  # Target Q-values list

        for state, action, new_state, reward, terminated in mini_batch:  # For each transition
            # Compute target Q-value
            target = torch.FloatTensor([reward]) if terminated else torch.FloatTensor(
                [reward + self.discount_factor_g * target_dqn(self.state_to_dqn_input(new_state, num_states)).max()])
            current_q = policy_dqn(self.state_to_dqn_input(state, num_states))  # Current Q-value
            current_q_list.append(current_q)

            # Update only the chosen action
            target_q = current_q.clone()
            target_q[action] = target  # Replace chosen action Q-value
            target_q_list.append(target_q)

        # Compute loss and backpropagation
        loss = self.loss_fn(torch.stack(current_q_list), torch.stack(target_q_list))
        self.optimizer.zero_grad()  # Reset gradients
        loss.backward()  # Compute gradients
        self.optimizer.step()  # Update network weights
        return loss  # Return loss

    def state_to_dqn_input(self, state, num_states):
        input_tensor = torch.zeros(num_states)  # Zero tensor
        input_tensor[state] = 1  # One-hot encode state
        return input_tensor  # Return input tensor

    def plot_results(self, rewards, epsilon_history):
        plt.figure(figsize=(12, 5))  # Create figure

        # Plot average reward per episode
        plt.subplot(121)
        avg_rewards = [np.mean(rewards[max(0, i - 100):i + 1]) for i in range(len(rewards))]
        plt.plot(avg_rewards)
        plt.title('Average Reward per Episode')
        plt.xlabel('Episodes')
        plt.ylabel('Average Reward')

        # Plot epsilon decay
        plt.subplot(122)
        plt.plot(epsilon_history)
        plt.title('Epsilon Decay')
        plt.xlabel('Episodes')
        plt.ylabel('Epsilon')

        plt.tight_layout()
        plt.savefig('docs/GraphiqueDQL/frozen_lake_optimized.png')  # Save plots
        plt.show()  # Show plots

    def test(self, episodes, is_slippery=False):
        # Load environment for testing
        env = gym.make('FrozenLake-v1', map_name="4x4", is_slippery=is_slippery, render_mode='human')
        num_states = env.observation_space.n  # Number of states
        num_actions = env.action_space.n  # Number of actions

        # Load pretrained model
        policy_dqn = DQN(in_states=num_states, h1_nodes=128, out_actions=num_actions)
        policy_dqn.load_state_dict(torch.load("Model/frozen_lake_dql_optimized.pt"))
        policy_dqn.eval()  # Evaluation mode

        success_count = 0  # Total successes
        for i in range(episodes):  # Run multiple test episodes
            state = env.reset()[0]  # Reset environment
            terminated = False
            truncated = False
            episode_success_count = 0  # Success count for this episode

            while not terminated and not truncated:  # Until episode ends
                env.render()  # Render environment during test
                with torch.no_grad():  # No gradients in test
                    action = policy_dqn(
                        self.state_to_dqn_input(state, num_states)).argmax().item()  # Choose optimal action
                state, reward, terminated, truncated, _ = env.step(action)  # Execute action

                if reward == 1.0:  # Goal reached
                    episode_success_count += 1

            print(
                f"Episode {i + 1}/{episodes} - Successes: {episode_success_count}/{1} - Accuracy: {episode_success_count * 100}%")

            success_count += episode_success_count  # Accumulate successes

        # Print overall accuracy
        total_accuracy = success_count / episodes * 100
        print(f"Overall Accuracy: {total_accuracy:.2f}%")

        env.close()  # Close environment after tests


if __name__ == '__main__':
    frozen_lake = FrozenLakeDQL_Optimized()  # Create instance of optimized DQL algorithm
    frozen_lake.train(25000, is_slippery=True)  # Train agent over 25,000 episodes
    frozen_lake.test(5, is_slippery=True)  # Test agent over 5 episodes
