import gymnasium as gym
from QLearning import QLearning
from SARSA import SARSA
import numpy as np
from numpy import loadtxt
from time import sleep

env = gym.make("CliffWalking-v1", render_mode="human")

#qlearning
print('Training using qlearning')
qlearning = QLearning(
    env=env,
    alpha=0.4,
    gamma=0.99,
    epsilon=0.7,
    epsilon_min=0.05,
    epsilon_dec=0.99,
    episodes=10000
)
q_table, _ = qlearning.train('C:/Users/Amir/Downloads/q-table-cliffwalking.csv')
#SARSA
print('Training using sarsa')
sarsa = QLearning(
    env=env,
    alpha=0.4,
    gamma=0.99,
    epsilon=0.7,
    epsilon_min=0.05,
    epsilon_dec=0.99,
    episodes=10000
)
sarsa_table, _ = sarsa.train('C:/Users/Amir/Downloads/sarsa-table-cliffwalking.csv')


# QLearning
print("Playing using QLearning")
(state, _) = env.reset()
rewards_q = 0
actions_q = 0
done = False

while not terminated or truncated:
    action = np.argmax(q_table[state])
    state, reward,terminated, truncated,info  = env.step(action)

    rewards_q = rewards_q + reward
    actions_q += 1
    sleep(0.001)
    

# Sarsa
print("Playing using Sarsa")
(state, _) = env.reset()
rewards_sarsa = 0
actions_sarsa = 0
done = False

while not terminated or truncated:
    action = np.argmax(sarsa_table[state])
    state, reward,terminated, truncated,info = env.step(action)

    rewards_sarsa = rewards_sarsa + reward
    actions_sarsa += 1
    sleep(0.001)

# Result
print(f"Actions by Qlearning: {actions_q}")
print(f"Rewards for Qlearning: {rewards_q}")
print(f"Actions by SARSA: {actions_sarsa}")
print(f"Rewards for SARSA: {rewards_sarsa}")
