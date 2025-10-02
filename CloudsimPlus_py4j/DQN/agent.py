import torch
import numpy as np
from model import DQN
from replay_buffer import ReplayBuffer
import os

class Agent:
    def __init__(self, state_dim, action_dim, lr=1e-4, gamma=0.99, epsilon=1.0, epsilon_min=0.05, epsilon_decay=0.998):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

        self.model = DQN(state_dim, action_dim)
        self.target_model = DQN(state_dim, action_dim)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        self.replay_buffer = ReplayBuffer(capacity=10000)

        self.update_target()

    def update_target(self):
        self.target_model.load_state_dict(self.model.state_dict())

    def select_action(self, state):
        if np.random.rand() < self.epsilon:
            return np.random.randint(self.action_dim)
        with torch.no_grad():
            state = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
            q_values = self.model(state)
            return torch.argmax(q_values).item()

    def store_experience(self, state, action, reward, next_state):
        self.replay_buffer.add(state, action, reward, next_state)

    def learn(self, batch_size=64):
        if len(self.replay_buffer) < batch_size:
            return
        states, actions, rewards, next_states = self.replay_buffer.sample(batch_size)

        states = torch.tensor(states, dtype=torch.float32)
        actions = torch.tensor(actions, dtype=torch.int64).unsqueeze(1)
        rewards = torch.tensor(rewards, dtype=torch.float32).unsqueeze(1)
        next_states = torch.tensor(next_states, dtype=torch.float32)

        q_values = self.model(states).gather(1, actions)
        next_q_values = self.target_model(next_states).max(1, keepdim=True)[0]
        target_q = rewards + self.gamma * next_q_values

        loss = torch.nn.functional.mse_loss(q_values, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def save(self, path_prefix="../models_dqn/agent"):
        os.makedirs(os.path.dirname(path_prefix), exist_ok=True)
        torch.save({
            "model_state_dict": self.model.state_dict(),
            "replay_buffer": self.replay_buffer.buffer,
            "epsilon": self.epsilon
        }, path_prefix + ".pth")
        print(f"Agent saved to {path_prefix}.pth")

    def load(self, path_prefix):
        if not os.path.exists(path_prefix + ".pth"):
            print(f" No saved model found at {path_prefix}.pth")
            return
        data = torch.load(path_prefix + ".pth")
        self.model.load_state_dict(data["model_state_dict"])
        self.update_target()
        self.replay_buffer.buffer = data["replay_buffer"]
        self.epsilon = data.get("epsilon", 1.0)
        print(f"Agent loaded from {path_prefix}.pth")
