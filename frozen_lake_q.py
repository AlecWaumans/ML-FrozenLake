import gymnasium as gym  # Library for reinforcement learning environments
import numpy as np  # Library for numerical computations
import matplotlib.pyplot as plt  # Library for plotting graphs
import pickle  # Library for file serialization/deserialization

def run(episodes, is_training=True, render=False, validate=False):
    """
    Runs the training or validation simulation for the Q-Learning agent.

    :param episodes: Number of episodes to run.
    :param is_training: Indicates if the agent is in training mode (True) or validation mode (False).
    :param render: Displays the environment if enabled.
    :param validate: Performs a strict validation phase if enabled.
    """
    # Create FrozenLake environment
    env = gym.make('FrozenLake-v1', map_name="4x4", is_slippery=True, render_mode='human' if render else None)

    # Initialize Q-table
    if is_training:
        # If training, initialize with small values
        q = np.full((env.observation_space.n, env.action_space.n), 0.1)
    else:
        # Otherwise, load saved Q-table from file
        with open('Model/frozen_lake8x8.pkl', 'rb') as f:
            q = pickle.load(f)

    # Hyperparameters
    learning_rate_a = 0.9  # Learning rate for Q-table update
    discount_factor_g = 0.99  # Discount factor for future rewards
    epsilon = 1.0  # Initial exploration parameter
    epsilon_min = 0.001  # Minimum epsilon
    epsilon_decay_rate = 0.0005  # Epsilon decay rate
    rng = np.random.default_rng()  # Random number generator

    # Variables to store metrics across episodes
    rewards_per_episode = np.zeros(episodes)
    losses_per_episode = np.zeros(episodes)
    accuracy_per_episode = np.zeros(episodes)
    exploration_vs_exploitation = np.zeros(episodes)

    # Main episode loop
    for i in range(episodes):
        print(f"Episode {i + 1}/{episodes}")  # Progress display
        state = env.reset()[0]  # Reset environment and get initial state
        terminated = False  # Episode end flag
        truncated = False  # Truncation flag
        total_loss = 0
        exploration_count = 0
        exploitation_count = 0

        while not terminated and not truncated:
            # Choose action: exploration or exploitation
            if is_training and rng.random() < epsilon:
                action = env.action_space.sample()  # Random choice (exploration)
                exploration_count += 1  # Increment exploration counter
            else:
                action = np.argmax(q[state, :])  # Choose from Q-table (exploitation)
                exploitation_count += 1  # Increment exploitation counter

            # Execute action and get transition
            new_state, reward, terminated, truncated, _ = env.step(action)

            # Manage rewards and penalties
            if terminated and reward == 1:  # Agent reached the goal
                reward = 100  # Strong positive reward
            elif terminated and reward == 0:  # Agent fell into a hole
                reward = -100  # Strong penalty
            else:
                reward = -1  # Penalty to encourage shorter paths
                if new_state in [5, 10, 14]:  # Intermediate states leading to success
                    reward += 10  # Small intermediate reward

            # Q-table update during training
            if is_training:
                old_q_value = q[state, action]  # Current Q value for state-action
                # Q-learning update formula
                q[state, action] += learning_rate_a * (
                        reward + discount_factor_g * np.max(q[new_state, :]) - q[state, action]
                )
                loss = abs(old_q_value - q[state, action])  # Track loss
                total_loss += loss  # Accumulate total loss

            # Move to new state
            state = new_state

        # Update epsilon (reduce exploration over time)
        epsilon = max(epsilon * (1 - epsilon_decay_rate), epsilon_min)

        # Store metrics for this episode
        rewards_per_episode[i] = reward
        losses_per_episode[i] = total_loss / (i + 1)  # Average cumulative loss
        accuracy_per_episode[i] = np.sum(rewards_per_episode[:i + 1] > 0) / (i + 1)  # Cumulative accuracy
        exploration_vs_exploitation[i] = exploration_count / (exploration_count + exploitation_count)

        print(
            f"Episode {i + 1}: Reward = {reward}, Accuracy = {accuracy_per_episode[i]:.2f}, Loss = {total_loss:.4f}")

    env.close()  # Close environment

    # Save Q-table after training
    if is_training:
        with open("Model/frozen_lake8x8.pkl", "wb") as f:
            pickle.dump(q, f)

    print("\nFinal Q-table:")
    print(q)

    # Strict validation phase if enabled
    if validate:
        validate_model(env, q, episodes=100)

    # Accuracy graph
    plt.figure(figsize=(12, 6))
    plt.plot(accuracy_per_episode, label="Accuracy", color="blue")
    plt.xlabel("Episodes")
    plt.ylabel("Accuracy")
    plt.title("Accuracy Evolution")
    plt.legend()
    plt.grid()
    plt.savefig('docs/GraphiqueQTable/precision_evolution.png')
    plt.show()

    # Exploration vs exploitation graph
    plt.figure(figsize=(12, 6))
    plt.plot(exploration_vs_exploitation, label="Exploration", color="red")
    plt.plot(1 - exploration_vs_exploitation, label="Exploitation", color="green")
    plt.xlabel("Episodes")
    plt.ylabel("Proportion")
    plt.title("Exploration vs Exploitation Evolution")
    plt.legend()
    plt.grid()
    plt.savefig('docs/GraphiqueQTable/exploration_vs_exploitation.png')
    plt.show()

    plt.figure(figsize=(12, 6))
    plt.plot(np.cumsum(rewards_per_episode), label="Cumulative Rewards", color="purple")
    plt.xlabel("Episodes")
    plt.ylabel("Cumulative Rewards")
    plt.title("Rewards Progression")
    plt.legend()
    plt.grid()
    plt.savefig('docs/GraphiqueQTable/cumulative_rewards.png')
    plt.show()

    save_q_table_as_image(q)  # Save Q-table as image


def validate_model(env, q, episodes=100):
    """
    Runs a strict validation phase to evaluate the learned Q-table.

    :param env: FrozenLake environment.
    :param q: Learned Q-table.
    :param episodes: Number of validation episodes.
    """

    print("\nValidation phase:")
    total_rewards = 0
    success_count = 0

    # Validation episodes loop
    for episode in range(episodes):
        state = env.reset()[0]  # Reset environment
        terminated = False  # Episode end flag
        truncated = False  # Truncation flag
        steps = []  # List of steps for traceability

        while not terminated and not truncated:
            # Strict exploitation: choose best action
            action = np.argmax(q[state, :])
            steps.append((state, action))  # Record state and action

            # Execute action
            state, reward, terminated, truncated, _ = env.step(action)

        total_rewards += reward  # Accumulate rewards
        if reward == 1:  # Count successes (goal reached)
            success_count += 1

    # Validation metrics
    average_reward = total_rewards / episodes  # Average reward
    accuracy = success_count / episodes  # Accuracy (success rate)

    print(f"Validation results over {episodes} episodes:")
    print(f" - Average reward: {average_reward:.2f}")
    print(f" - Accuracy: {accuracy:.2f}")

def save_q_table_as_image(q):
    """
    Saves the Q-table as an image.

    :param q: Q-table to save.
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.axis('tight')  # Disable axes
    ax.axis('off')  # Hide axes
    table = ax.table(cellText=np.round(q, 2),  # Cell text rounded to 2 decimals
                     colLabels=[f"Action {i}" for i in range(q.shape[1])],  # Column labels
                     rowLabels=[f"State {i}" for i in range(q.shape[0])],  # Row labels
                     loc='center',  # Centered table
                     cellLoc='center')  # Centered cells
    table.auto_set_font_size(False)  # Disable auto font size
    table.set_fontsize(10)  # Set font size
    table.auto_set_column_width(col=list(range(len(q[0]))))  # Adjust column widths
    plt.title("Final Q-Table")  # Title
    plt.savefig('docs/GraphiqueQTable/q_table_final.png')  # Save image
    plt.show()  # Show image


if __name__ == '__main__':
    # Training phase
    run(25000, is_training=True, render=False)  # Run training over 1000 episodes

    # Strict validation phase
    run(5, is_training=False, render='human', validate=True)  # Run validation
