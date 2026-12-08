import gymnasium as gym
from day3 import PolicyNetwork
import torch
import torch.optim as optim
# Run CartPole-v1 with random actions for several episodes. Print observation shape, action space, rewards, and episode lengths.

env = gym.make("CartPole-v1", render_mode="human", max_episode_steps=200)
policy = PolicyNetwork()
optimizer = optim.Adam(policy.parameters(), lr=1e-2)
# Reset environment to start a new episode
observation, info = env.reset()
# observation: what the agent can "see" - cart position, velocity, pole angle, etc.
# info: extra debugging information (usually not needed for basic learning)


print(f"Starting observation: {observation}")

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

print(f"Episode finished. Total reward: {total_reward}, Episode length: {episode_length}")
env.close()

def calculate_returns(rewards, gamma=0.99):
    returns = []
    R = 0

    for r in reversed(rewards):
        R = r + gamma * R
        returns.insert(0, R)

    return returns

# G_t = r_t + gamma * r_{t+1} + gamma^2 * r_{t+2} + ...
# total_reward is only G_0 with gamma=1 (sum of the whole episode).
returns = torch.tensor(calculate_returns(rewards, gamma=0.99), dtype=torch.float32)
log_probs = torch.stack(log_probs)

loss = -torch.mean(log_probs * returns)

optimizer.zero_grad()
loss.backward()
optimizer.step()

print("Returns:", returns)
print("Loss:", loss.item())