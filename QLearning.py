import numpy as np
import random
from numpy import savetxt

class QLearning:
    def __init__(self,env,alpha,gamma,epsilon,epsilon_min,epsilon_dec,episodes):
        self.env=env
        self.q_table=np.zeros([env.observation_space.n,env.action_space.n])
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_dec = epsilon_dec
        self.episodes = episodes

    def select_action(self,state):
        randomnumber=random.uniform(0,1)
        if randomnumber < self.epsilon:
            return self.env.action_space.sample() #Explore
        return np.argmax(self.q_table[state]) #Exploit
        
    def train(self, filename):
        actions_per_episode = []
        for i in range(self.episodes):
            state, _ = self.env.reset()
            done = False
            total_reward = 0

            while not done:
                action = self.select_action(state)
                next_state, reward, truncated, terminated, info = self.env.step(action)
                done = truncated or terminated

                old_value = self.q_table[state, action]
                next_max = np.max(self.q_table[next_state])
                new_value = old_value + self.alpha * (reward + self.gamma * next_max - old_value)
                self.q_table[state, action] = new_value

                state = next_state
                total_reward += reward

            actions_per_episode.append(total_reward)

            if i % 100 == 0:
                print(f"Episode {i}, Total Reward: {total_reward}, Epsilon: {self.epsilon:.4f}")

            if self.epsilon > self.epsilon_min:
                self.epsilon *= self.epsilon_dec

        savetxt(filename, self.q_table, delimiter=",")
        return self.q_table, actions_per_episode        