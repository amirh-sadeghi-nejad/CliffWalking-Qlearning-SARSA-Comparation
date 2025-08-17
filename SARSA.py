import numpy as np
import random
from numpy import savetxt

class SARSA:
    def __init__(self, env, alpha, gamma, epsilon, epsilon_min, epsilon_dec, episodes):
        self.env = env
        self.q_table = np.zeros([env.observation_space.n, env.action_space.n])
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_dec = epsilon_dec
        self.episodes = episodes

    def select_action(self, state):
        if random.uniform(0, 1) < self.epsilon:
            return self.env.action_space.sample()
        return np.argmax(self.q_table[state])

    def train(self, filename):
        rewards_per_episode = []

        for ep in range(self.episodes):
            state, _ = self.env.reset()
            action = self.select_action(state)

            total_reward = 0
            done = False

            while not done:
                next_state, reward, terminated, truncated, _ = self.env.step(action)
                done = terminated or truncated
                next_action = self.select_action(next_state)

                # SARSA update rule
                predict = self.q_table[state, action]
                target = reward + self.gamma * self.q_table[next_state, next_action]
                self.q_table[state, action] = predict + self.alpha * (target - predict)

                state = next_state
                action = next_action
                total_reward += reward

            rewards_per_episode.append(total_reward)

            if ep % 100 == 0:
                print(f"Episode {ep}, Total Reward: {total_reward}, Epsilon: {self.epsilon:.4f}")

            # Decay epsilon
            if self.epsilon > self.epsilon_min:
                self.epsilon *= self.epsilon_dec

        savetxt(filename, self.q_table, delimiter=",")
        return self.q_table, rewards_per_episode
