import gymnasium as gym
from day3 import PolicyNetwork
import torch
import torch.optim as optim
import matplotlib

# Gym's human renderer uses OpenGL. The default GTK4Agg backend also
# creates a GL context and can segfault (gdk_gl_context_make_current).
matplotlib.use("GTK4Cairo")
import numpy as np

import matplotlib.pyplot as plt
# Run CartPole-v1 with random actions for several episodes. Print observation shape, action space, rewards, and episode lengths.

def calculate_returns(rewards, gamma=0.99):
    returns = []
    R = 0

    for r in reversed(rewards):
        R = r + gamma * R
        returns.insert(0, R)

    return returns

# Training loop
episode_rewards = []
episode_lengths = []
episode_losses = []

env = gym.make("CartPole-v1", max_episode_steps=200)
policy = PolicyNetwork()
optimizer = optim.Adam(policy.parameters(), lr=1e-3)
# Reset environment to start a new episode

# observation: what the agent can "see" - cart position, velocity, pole angle, etc.
# info: extra debugging information (usually not needed for basic learning)

for episode in range(1000):
    observation, info = env.reset()
    # Collect episode
    episode_over = False
    episode_length = 0
    total_reward = 0
    rewards = []
    log_probs = []

    while not episode_over:
        state = torch.tensor(observation, dtype=torch.float32)

        distribution = policy(state)
        action = distribution.sample()

        log_prob = distribution.log_prob(action)
        log_probs.append(log_prob)

        observation, reward, terminated, truncated, info = env.step(
            action.item()
        )

        total_reward += reward
        rewards.append(reward)
        episode_length += 1

        episode_over = terminated or truncated
    # Calculate returns
    returns = torch.tensor(calculate_returns(rewards, gamma=0.99), dtype=torch.float32)
    # returns = (returns - returns.mean()) / (
    #     returns.std(unbiased=False) + 1e-8
    # )
    # Calculate loss
    log_probs = torch.stack(log_probs)
    loss = -torch.mean(log_probs * returns)
    # Update policy
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    episode_rewards.append(total_reward)
    episode_lengths.append(episode_length)
    episode_losses.append(loss.item())

    print(f"Episode {episode + 1} finished. Total reward: {total_reward}, Episode length: {episode_length}, Loss: {loss.item()}")

# Close the pygame/OpenGL window before matplotlib opens its own display.
env.close()

window = 20
# Calculate moving average
moving_avg = np.convolve(
    episode_rewards,
    np.ones(window) / window,
    mode="valid"
)

fig, axes = plt.subplots(2, 1, figsize=(12, 8))

# Episode reward
axes[0].plot(episode_rewards, alpha=0.35, label="Episode reward")
axes[0].plot(
    range(window - 1, len(episode_rewards)),
    moving_avg,
    label=f"{window}-episode moving average"
)
axes[0].set_xlabel("Episode")
axes[0].set_ylabel("Total reward")
axes[0].set_title("REINFORCE Training Performance")
axes[0].legend()
axes[0].grid(True)

# Training loss
axes[1].plot(episode_losses, alpha=0.7, label="Episode loss")
axes[1].set_xlabel("Episode")
axes[1].set_ylabel("Loss")
axes[1].set_title("Policy Loss")
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()
plt.savefig("day6_results.png", dpi=150)
plt.show()
