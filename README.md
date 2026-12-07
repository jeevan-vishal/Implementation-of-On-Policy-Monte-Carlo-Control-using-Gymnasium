# Implementation-of-On-Policy-Monte-Carlo-Control-using-Gymnasium
---

## Aim

To implement **Monte Carlo Control** using the Gymnasium `FrozenLake-v1` environment and learn an improved policy by estimating the action-value function from complete episodes.

---

## Problem Statement

The `FrozenLake-v1` environment consists of frozen tiles, holes, a start state, and a goal state. The agent must learn a policy that helps it reach the goal while avoiding holes.

The objective of this experiment is to:

1. Generate complete episodes using the Gymnasium environment.
2. Estimate the action-value function $Q(s,a)$ using Monte Carlo returns.
3. Use epsilon-greedy action selection for exploration and exploitation.
4. Improve the policy based on the learned Q-values.
5. Display the final Q-table, estimated state-value function, learned policy, and learning curve.

---

## Software Requirements

```bash
pip install gymnasium numpy matplotlib
```

---

## Environment Description

The FrozenLake-v1 environment is a 4×4 grid-world environment provided by Gymnasium. The agent starts at the starting tile and must reach the goal tile while avoiding holes. The frozen surface is slippery, so the agent may not move in the intended direction every time. The environment consists of 16 states and 4 actions (Left, Down, Right, Up). The agent receives a reward of +1 for reaching the goal and 0 for other moves. The episode ends when the agent reaches the goal, falls into a hole, or exceeds the maximum step limit.

## Theory

Monte Carlo methods learn from **complete episodes**. An episode is a sequence of states, actions, and rewards:

$$
S_0, A_0, R_1, S_1, A_1, R_2, \ldots, S_T
$$

The return from time step $t$ is:

$$
G_t = R_{t+1} + \gamma R_{t+2} + \gamma^2 R_{t+3} + \cdots
$$

Monte Carlo Control estimates the action-value function:

$$
Q(s,a)
$$

The incremental update rule is:

$$
Q(s,a) \leftarrow Q(s,a) + \alpha \left[G_t - Q(s,a)\right]
$$

Where:

| Symbol | Meaning |
|---|---|
| $s$ | Current state |
| $a$ | Action taken in state $s$ |
| $G_t$ | Return from time step $t$ |
| $Q(s,a)$ | Action-value estimate |
| $\alpha$ | Learning rate |
| $\gamma$ | Discount factor |

---

## Epsilon-Greedy Policy

Monte Carlo Control uses epsilon-greedy action selection.

With probability $\epsilon$, the agent explores by selecting a random action.

With probability $1 - \epsilon$, the agent exploits by selecting the action with the highest Q-value.

The greedy action is selected as:

$$
a = \arg\max_a Q(s,a)
$$

The final learned policy is:

$$
\pi(s) = \arg\max_a Q(s,a)
$$

---

## Algorithm

1. Initialize the FrozenLake environment, Q-table, learning rate, discount factor, epsilon value, and number of episodes.

2. Reset the environment and generate an episode by selecting actions using the epsilon-greedy policy.

3. Store the state, action, and reward for each step until the episode terminates or reaches the maximum step limit.

4. Calculate the discounted return \(G\) by traversing the episode backward and update Q-values using the incremental Monte Carlo update rule.

5. For fixed epsilon, maintain the same exploration rate; for decaying epsilon, gradually decrease epsilon using the decay rate until it reaches the minimum value.

6. Extract the greedy policy and state-value function, display the Q-table and average reward, plot the learning curve, and close the environment.

## Python Program

```python
import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt

# -------------------------------------------------
# Create Environment
# -------------------------------------------------

# Create FrozenLake environment
env = gym.make("FrozenLake-v1", is_slippery=True)

# Environment details
n_states = env.observation_space.n
n_actions = env.action_space.n

# -------------------------------------------------
# Hyperparameters
# -------------------------------------------------

num_episodes = 20000
gamma = 0.99
alpha = 0.1

epsilon = 0.995  # Fixed epsilon value

max_steps_per_episode = 100

# -------------------------------------------------
# Initialize Q-table
# -------------------------------------------------

Q = np.zeros((n_states, n_actions))
episode_rewards = []

# -------------------------------------------------
# Epsilon-Greedy Action Selection
# -------------------------------------------------

def epsilon_greedy_action(state, epsilon):
    """
    Selects an action using epsilon-greedy policy.
    """
    if np.random.random() < epsilon:
        return env.action_space.sample()      # Explore
    else:
        return np.argmax(Q[state])            # Exploit
print("Name: Jeevan Vishal.G.D")
print("Register Number: 212224240062")


# -------------------------------------------------
# Generate One Complete Episode
# -------------------------------------------------

def generate_episode(epsilon):
    """
    Generates one episode using the fixed epsilon-greedy policy.
    Returns a list of (state, action, reward).
    """
    episode = []
    state, info = env.reset()

    for _ in range(max_steps_per_episode):
        action = epsilon_greedy_action(state, epsilon)
        next_state, reward, terminated, truncated, info = env.step(action)
        episode.append((state, action, reward))
        state = next_state

        if terminated or truncated:
            break

    return episode

# -------------------------------------------------
# Monte Carlo Control
# -------------------------------------------------

for episode_num in range(num_episodes):
    # Generate one complete episode using fixed epsilon
    episode = generate_episode(epsilon)
    G = 0

    # Process episode backwards
    for state, action, reward in reversed(episode):
        G = gamma * G + reward
        # Incremental Monte Carlo update
        Q[state, action] = Q[state, action] + alpha * (G - Q[state, action])

    # Store episode reward
    episode_rewards.append(sum([step[2] for step in episode]))

# -------------------------------------------------
# Extract Greedy Policy
# -------------------------------------------------

optimal_policy = np.argmax(Q, axis=1)
state_values = np.max(Q, axis=1)

# -------------------------------------------------
# Display Results
# -------------------------------------------------

def print_policy(policy):
    action_symbols = {
        0: "L",
        1: "D",
        2: "R",
        3: "U"
    }
    policy_grid = np.array(
        [action_symbols[action] for action in policy]
    ).reshape(4, 4)

   
    print("\nLearned Policy:")
    print(policy_grid)

def print_value_function(values):
    print("\nEstimated State-Value Function:")
    print(np.round(values.reshape(4, 4), 3))

print("\nFinal Q-table:")
print(np.round(Q, 3))

print_value_function(state_values)
print_policy(optimal_policy)

success_rate = np.mean(episode_rewards[-1000:])
print("\nAverage reward over last 1000 episodes:", success_rate)

print("Name: Jeevan Vishal.G.D")
print("Register Number: 212224240062")

# -------------------------------------------------
# Plot Learning Curve
# -------------------------------------------------

window = 500
moving_average = np.convolve(
    episode_rewards,
    np.ones(window) / window,
    mode="valid"
)

plt.figure(figsize=(8, 5))
plt.plot(moving_average)
plt.xlabel("Episode")
plt.ylabel("Average Reward")
plt.title("Monte Carlo Control Learning Curve")
plt.grid(True)
plt.show()

env.close()
```

---

## Output

<img width="513" height="743" alt="image" src="https://github.com/user-attachments/assets/67bff5e2-5202-4e4d-8101-58910c993377" />

<img width="928" height="627" alt="image" src="https://github.com/user-attachments/assets/6c8e9b4a-0937-4a83-a85d-0424d3efefb8" />


## Result

Monte Carlo Control was implemented successfully in the FrozenLake-v1 environment using both fixed epsilon and decaying epsilon strategies. The Q-table was updated using episode returns, and the greedy policy and state-value function were extracted. The learning performance was evaluated using the average reward and learning curve, demonstrating the agent's learning behaviour through exploration and exploitation.


---

## Inference

The fixed epsilon approach maintains a constant exploration rate, causing the agent to continue taking random actions throughout training. In contrast, the decaying epsilon approach initially explores the environment and gradually shifts toward exploitation of learned Q-values. Therefore, decaying epsilon generally provides a better balance between exploration and exploitation and can improve learning performance in the FrozenLake environment. However, actual performance depends on the stochastic environment and training outcomes.







---
