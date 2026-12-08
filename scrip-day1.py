import gymnasium as gym
# Run CartPole-v1 with random actions for several episodes. Print observation shape, action space, rewards, and episode lengths.

env = gym.make("CartPole-v1", render_mode="human", max_episode_steps=200)
# Reset environment to start a new episode
observation, info = env.reset()
# observation: what the agent can "see" - cart position, velocity, pole angle, etc.
# info: extra debugging information (usually not needed for basic learning)


print(f"Starting observation: {observation}")

episode_over = False
episode_length = 0
total_reward = 0

while not episode_over:
    # Choose an action: 0 = push cart left, 1 = push cart right
    action = env.action_space.sample()  # Random action
    observation, reward, terminated, truncated, info = env.step(action)
    total_reward += reward
    episode_length += 1
    episode_over = terminated or truncated

    print(f"Action: {action}, Reward: {reward}, Observation: {observation.shape}")

print(f"Episode finished. Total reward: {total_reward}, Episode length: {episode_length}")
env.close()

