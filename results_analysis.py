import gymnasium as gym
from day3 import PolicyNetwork
import torch
import torch.optim as optim
import matplotlib

# Gym's human renderer uses OpenGL. The default GTK4Agg backend also
# creates a GL context and can segfault (gdk_gl_context_make_current).
matplotlib.use("GTK4Cairo")
import random
import numpy as np

import matplotlib.pyplot as plt

GAMMA = 0.99
LEARNING_RATE = 1e-3
NUM_EPISODES = 1000
SEEDS = (1, 42, 123, 456)
MOVING_AVERAGE_WINDOW = 50
TAIL_EPISODES = 100
EARLY_RETURN = 100
SOLVED_RETURN = 195

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def calculate_full_return(rewards, gamma=GAMMA):
    R = 0
    for r in reversed(rewards):
        R = r + gamma * R
    return R


def calculate_reward_to_go(rewards, gamma=GAMMA):
    reward_to_go = []
    R = 0

    for r in reversed(rewards):
        R = r + gamma * R
        reward_to_go.insert(0, R)

    return reward_to_go


def moving_average(values, window):
    return np.convolve(values, np.ones(window) / window, mode="valid")


def episode_of_first_crossing(run, threshold, window=MOVING_AVERAGE_WINDOW):
    smooth = moving_average(np.asarray(run, dtype=np.float64), window)
    hits = np.flatnonzero(smooth >= threshold)
    if hits.size == 0:
        return None
    return int(hits[0] + window)


def moving_average_relapsed(run, threshold, window=MOVING_AVERAGE_WINDOW):
    smooth = moving_average(np.asarray(run, dtype=np.float64), window)
    hits = np.flatnonzero(smooth >= threshold)
    if hits.size == 0:
        return False
    return bool(np.any(smooth[hits[0] + 1 :] < threshold))


def measure_run(run):
    values = np.asarray(run, dtype=np.float64)
    tail = values[-TAIL_EPISODES:]
    episodes_to_solved = episode_of_first_crossing(values, SOLVED_RETURN)
    if episodes_to_solved is None:
        failure = "never"
    elif moving_average_relapsed(values, SOLVED_RETURN):
        failure = "relapsed"
    else:
        failure = None
    return {
        "final": float(tail.mean()),
        "within_std": float(tail.std(ddof=1)),
        "tail_min": float(tail.min()),
        "frac_solved": float(np.mean(tail >= SOLVED_RETURN)),
        "eps_100": episode_of_first_crossing(values, EARLY_RETURN),
        "eps_195": episodes_to_solved,
        "failure": failure,
    }


def mean_std_text(values, digits=1):
    values = np.asarray(list(values), dtype=np.float64)
    if values.size == 0:
        return "n/a"
    if values.size == 1:
        return f"{values[0]:.{digits}f}"
    return f"{values.mean():.{digits}f} ± {values.std(ddof=1):.{digits}f}"


def crossing_text(episodes):
    reached = [episode for episode in episodes if episode is not None]
    if not reached:
        return "not reached"
    text = mean_std_text(reached, digits=0)
    if len(reached) < len(episodes):
        text += f" ({len(reached)}/{len(episodes)} reached)"
    return text


def percent_text(fractions):
    values = np.asarray(list(fractions), dtype=np.float64) * 100
    if values.size == 1:
        return f"{values[0]:.0f}%"
    return f"{values.mean():.0f}% ± {values.std(ddof=1):.0f}%"


def print_results_table(results):
    methods = (
        ("full_return", "full return"),
        ("reward_to_go", "reward-to-go"),
    )
    columns = (
        ("method", 14),
        ("final return", 16),
        ("within-run std", 16),
        ("tail min", 14),
        ("frac >= 195", 14),
        ("eps to MA>=100", 26),
        ("eps to MA>=195", 26),
    )
    measured = {}
    header = "  ".join(name.ljust(width) for name, width in columns)
    rule = "-" * len(header)

    print()
    print(f"Results over seeds {SEEDS}")
    print(
        "Final metrics use the last "
        f"{TAIL_EPISODES} training episodes from the stochastic policy."
    )
    print(
        "Learning speed is the first episode whose "
        f"{MOVING_AVERAGE_WINDOW}-episode moving average crosses the threshold."
    )
    print("Each cell is the mean ± sample std across seeds.")
    print(header)
    print(rule)

    for method, label in methods:
        metrics = [measure_run(run) for run in results[method]]
        measured[method] = metrics
        cells = (
            label,
            mean_std_text(m["final"] for m in metrics),
            mean_std_text(m["within_std"] for m in metrics),
            mean_std_text(m["tail_min"] for m in metrics),
            percent_text(m["frac_solved"] for m in metrics),
            crossing_text([m["eps_100"] for m in metrics]),
            crossing_text([m["eps_195"] for m in metrics]),
        )
        print("  ".join(cell.ljust(width) for cell, (_, width) in zip(cells, columns)))

    print()
    print(
        "Failures: the moving average never reaches "
        f"{SOLVED_RETURN:.0f}, or reaches it and later drops below."
    )
    for method, label in methods:
        notes = []
        for seed, metrics in zip(SEEDS, measured[method]):
            if metrics["failure"] == "never":
                notes.append(f"seed {seed} never reached")
            elif metrics["failure"] == "relapsed":
                notes.append(f"seed {seed} relapsed")
        print(f"  {label}: {'; '.join(notes) if notes else 'none'}")
    print()


def train(method, seed, num_episodes=NUM_EPISODES):
    set_seed(seed)
    env = gym.make("CartPole-v1", max_episode_steps=200)
    policy = PolicyNetwork()
    optimizer = optim.Adam(policy.parameters(), lr=LEARNING_RATE)

    episode_rewards = []
    first_episode_rewards = None
    observation, info = env.reset(seed=seed)

    for episode in range(num_episodes):
        episode_over = False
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
            episode_over = terminated or truncated

        log_probs = torch.stack(log_probs)
        if method == "full_return":
            full_return = calculate_full_return(rewards, gamma=GAMMA)
            loss = -torch.mean(log_probs) * full_return
        elif method == "reward_to_go":
            returns = torch.tensor(
                calculate_reward_to_go(rewards, gamma=GAMMA),
                dtype=torch.float32,
            )
            loss = -torch.mean(log_probs * returns)
        else:
            raise ValueError(f"Unknown method: {method}")

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        episode_rewards.append(total_reward)
        if first_episode_rewards is None:
            first_episode_rewards = list(rewards)

        print(
            f"{method} seed {seed} | episode {episode + 1} | "
            f"reward {total_reward:.0f} | loss {loss.item():.3f}"
        )

        observation, info = env.reset()

    env.close()
    return episode_rewards, first_episode_rewards


def plot_comparison(results, example_rewards):
    methods = (
        ("full_return", "Full return", "C0"),
        ("reward_to_go", "Reward-to-go", "C1"),
    )
    window = MOVING_AVERAGE_WINDOW

    fig, axes = plt.subplots(
        len(SEEDS),
        1,
        figsize=(12, 4 * len(SEEDS)),
        sharex=True,
        sharey=True,
    )

    for seed_index, (ax, seed) in enumerate(zip(axes, SEEDS)):
        for method, label, color in methods:
            run = np.asarray(results[method][seed_index], dtype=np.float32)
            ax.plot(run, color=color, alpha=0.25, linewidth=0.8)
            smooth = moving_average(run, window)
            ax.plot(
                range(window - 1, len(run)),
                smooth,
                color=color,
                linewidth=2,
                label=label,
            )

        ax.axhline(200, color="gray", linestyle="--", label="Max reward (200)")
        ax.set_ylabel("Total reward")
        ax.set_title(f"Seed {seed}")
        ax.legend()
        ax.grid(True)

    axes[-1].set_xlabel("Episode")
    fig.suptitle("REINFORCE: full return vs reward-to-go")
    plt.tight_layout()
    plt.savefig("day9_comparison.png", dpi=150)

    full_return = calculate_full_return(example_rewards, gamma=GAMMA)
    full_weights = [full_return] * len(example_rewards)
    reward_to_go = calculate_reward_to_go(example_rewards, gamma=GAMMA)
    plt.figure(figsize=(12, 4))
    plt.plot(full_weights, label="Full return")
    plt.plot(reward_to_go, label="Reward-to-go")
    plt.xlabel("Timestep")
    plt.ylabel("Return weight")
    plt.title(
        f"Credit assignment on the first episode (length {len(example_rewards)})"
    )
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("day9_credit.png", dpi=150)
    plt.show()


def main():
    results = {}
    example_rewards = None

    for method in ("full_return", "reward_to_go"):
        runs = []
        for seed in SEEDS:
            episode_rewards, first_episode_rewards = train(method, seed)
            runs.append(episode_rewards)
            if example_rewards is None:
                example_rewards = first_episode_rewards
        results[method] = runs

    print_results_table(results)
    plot_comparison(results, example_rewards)


if __name__ == "__main__":
    main()
