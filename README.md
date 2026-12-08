# Reinforcement Learning — CartPole with REINFORCE

## Overview

This project explores the fundamentals of reinforcement learning through a classic control problem: **CartPole**.

The main objective was to understand and implement the REINFORCE algorithm, a Monte Carlo policy-gradient method, using Python, PyTorch, and Gymnasium.

Rather than starting with a complex reinforcement-learning algorithm, the project was developed incrementally. Each iteration introduced a new concept, building from the definition of a policy network to training, experimental comparisons, and result analysis.

## Project Development

The project was developed through the following iterations:

### 1. Policy Network

**File:** `policy_network.py`

Established the foundation of the agent by implementing a neural network that represents its policy.

- Defined a neural network that receives the CartPole observation as input.
- Used a hidden layer with a Tanh activation function.
- Produced action logits representing the two possible actions: push left or push right.
- Used PyTorch's `Categorical` distribution to model a stochastic policy.
- Explored action sampling and log-probability calculations.

**Key concept:** A policy maps environment observations to a probability distribution over possible actions.

### 2. Episode Collection and Returns

**File:** `episode_collection_and_returns.py`

Implemented the interaction between the agent and the environment, focusing on collecting experience from complete episodes.

- Used Gymnasium to initialize and interact with CartPole.
- Collected observations, actions, and rewards throughout an episode.
- Implemented discounted return calculation using the discount factor (\(\gamma\)).
- Explored how future rewards contribute to the return associated with each timestep.

**Key concept:** The return measures the discounted sum of future rewards and provides the learning signal for policy-gradient methods.

### 3. REINFORCE Update

**File:** `reinforce_update.py`

Implemented the core REINFORCE policy-gradient update.

- Collected action log-probabilities during an episode.
- Calculated reward-to-go for each timestep.
- Defined the policy-gradient loss using the log-probability of sampled actions and their corresponding returns.
- Used PyTorch's automatic differentiation and the Adam optimizer to update the policy parameters.

**Key concept:** REINFORCE increases the probability of actions associated with higher returns through gradient ascent on expected reward.

### 4. Training Loop

**File:** `training_loop.py`

Extended the single-episode implementation into a complete training process.

- Repeated the episode collection and policy update process over multiple episodes.
- Reset the environment between episodes.
- Tracked episode rewards, lengths, and training loss.
- Investigated learning behavior and debugging considerations.
- Explored how learning rate and training duration affect the optimization process.

**Key concept:** Policy-gradient algorithms learn through repeated cycles of collecting experience and updating policy parameters.

### 5. Return Estimator Comparison

**File:** `return_estimator_comparison.py`

Investigated how different return estimators affect REINFORCE learning.

Compared two approaches:

- **Full episode return:** Every action in an episode is weighted by the same discounted episode return.
- **Reward-to-go:** Each action is weighted only by the discounted rewards received from that timestep onward.

The experiment kept the network architecture, optimizer, learning rate, discount factor, and training duration consistent between approaches.

**Key concept:** Reward-to-go improves credit assignment by excluding rewards that occurred before an action was taken, reducing the variance of the policy-gradient estimate.

### 6. Seed Reproducibility

**File:** `seed_reproducibility.py`

Investigated how random initialization and environment randomness influence training outcomes.

- Repeated experiments across multiple random seeds.
- Set seeds for Python, NumPy, PyTorch, and the Gymnasium environment.
- Compared learning curves across independent runs.
- Examined variability in learning speed and final performance.

**Key concept:** A single successful run is not sufficient evidence of reliable learning. Repeated experiments help distinguish consistent behavior from outcomes that depend heavily on random initialization.

### 7. Results Analysis

**File:** `results_analysis.py`

Consolidated and interpreted the experimental results.

Compared the two return estimators using:

- Final average training return.
- Variability in episode returns.
- Learning speed, measured by moving-average thresholds.
- Frequency of episodes reaching near-maximum reward.
- Differences in behavior across random seeds.

The analysis also considered failure cases and limitations, distinguishing between observed results and possible explanations.

**Key concept:** Experimental evaluation requires more than observing a learning curve. Variability, consistency, and limitations are important when interpreting results.

## Experimental Results

The experiments showed a substantial difference between the two return estimators.

Across four random seeds, the average return over the final 100 training episodes was:

| Method | Final return (mean ± std) |
|---|---:|
| Full episode return | 11.9 ± 0.5 |
| Reward-to-go | 168.2 ± 22.4 |

Reward-to-go performed considerably better under the tested configuration. However, results also varied across seeds, and the agent did not consistently reach or maintain near-maximum performance.

This highlighted an important aspect of policy-gradient methods: even when an algorithm demonstrates learning, training stability and sensitivity to randomness remain relevant challenges.

*Note: CartPole was configured with a 200-step episode limit, so the maximum possible episode return in these experiments was 200. The reported results are training metrics, not independent evaluation results.*

## Technologies

- **Python** — Main programming language.
- **PyTorch** — Neural network implementation, probability distributions, automatic differentiation, and optimization.
- **Gymnasium** — CartPole environment and agent-environment interaction.
- **NumPy** — Numerical operations and experimental analysis.
- **Matplotlib** — Learning curves and result visualization.

## Final Takeaway

This project provided a practical introduction to policy-gradient reinforcement learning, from modeling a stochastic policy to implementing REINFORCE and evaluating its behavior experimentally.

The main outcome was not simply training an agent to balance a pole, but developing an understanding of how policy-gradient updates work, why credit assignment matters, and why reproducibility and experimental analysis are essential when studying learning algorithms.