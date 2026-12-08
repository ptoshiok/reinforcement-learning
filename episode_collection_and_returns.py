import gymnasium as gym
from day3 import PolicyNetwork
import torch
# Run CartPole-v1 with random actions for several episodes. Print observation shape, action space, rewards, and episode lengths.

env = gym.make("CartPole-v1", render_mode="human", max_episode_steps=200)
policy = PolicyNetwork()
# Reset environment to start a new episode
observation, info = env.reset()
# observation: what the agent can "see" - cart position, velocity, pole angle, etc.
# info: extra debugging information (usually not needed for basic learning)


print(f"Starting observation: {observation}")

episode_over = False
episode_length = 0
total_reward = 0
rewards = []

while not episode_over:
    state = torch.tensor(observation, dtype=torch.float32)

    distribution = policy(state)
    action = distribution.sample()

    log_prob = distribution.log_prob(action)

    observation, reward, terminated, truncated, info = env.step(
        action.item()
    )

    total_reward += reward
    rewards.append(reward)
    episode_length += 1

    episode_over = terminated or truncated

print(f"Episode finished. Total reward: {total_reward}, Episode length: {episode_length}")
env.close()

def calculate_returns(rewards, gamma=0.99):
    returns = []
    R = 0

    for r in reversed(rewards):
        R = r + gamma * R
        returns.insert(0, R)

    return returns

print("Returns:", calculate_returns(rewards, gamma=0.99))