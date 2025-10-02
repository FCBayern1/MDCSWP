import torch
import torch.nn as nn
import torch.optim as optim

from PPOActorCritic import PPOActorCritic


def normalize_tensor(x):
    if torch.isnan(x).any():
        print("!!!NaN:", x)
    std = x.std()
    if torch.isnan(std) or std < 1e-8:
        return x - x.mean()

    return (x - x.mean()) / (x.std() + 1e-8)

class PPOAgent:
    def __init__(self, name, state_dim, action_dim, gamma=0.99, clip_eps=0.1,
                 update_epochs=20, lr=3e-4, gae_lambda=0.95, value_coef=0.8, entropy_coef=0.01, train_threshold = 500):
        self.name = name
        self.gamma = gamma # discount factor
        self.clip_eps = clip_eps # clip factors, prevent the policy upgrading too fast, control the ratio between [1-e, 1+e]
        self.update_epochs = update_epochs # Iteration number of the buffer
        self.gae_lambda = gae_lambda # The weight coefficient λ of GAE is the moderating factor for balancing bias-variance
        self.value_coef = value_coef # The loss weight coefficient of Critic
        self.entropy_coef = entropy_coef # The entropy reward coefficient (encouraging strategy exploration) is often 0.01 to 0.001

        self.policy = PPOActorCritic(state_dim, action_dim) # contains both actor and critic network
        self.optimizer = optim.Adam(self.policy.parameters(), lr=lr)

        self.buffer = {
            'states': [],
            'actions': [],
            'log_probs': [],
            'rewards': [],
            'values': [],
            'dones': [],
            'next_states': [],
        }

        # Training log for plotting
        self.train_log = {
            'policy_loss': [],
            'value_loss': [],
            'entropy': [],
        }
        self.train_threshold = train_threshold

    def select_action(self, state):
        state_tensor = torch.FloatTensor(state).unsqueeze(0)
        with torch.no_grad():
            logits, value = self.policy(state_tensor)
            logits = torch.clamp(logits, -20, 20)
            dist = torch.distributions.Categorical(logits=logits)
            action = dist.sample()
            log_prob = dist.log_prob(action)

            if torch.isnan(logits).any():
                print("logits has NaN in select_action:", logits)
            if torch.isnan(log_prob):
                print("log_prob is NaN in select_action")

        return action.item(), log_prob.item(), value.item()

    def store_transition(self, state, action, reward, next_state, done, log_prob, value):
        self.buffer['states'].append(state)
        self.buffer['actions'].append(action)
        self.buffer['log_probs'].append(log_prob)
        self.buffer['rewards'].append(reward)
        self.buffer['values'].append(value)
        self.buffer['dones'].append(done)
        self.buffer['next_states'].append(next_state)
        if len(self.buffer['rewards']) >= self.train_threshold:
            print(f"[AUTO TRAIN] {self.name} Buffer size reached {self.train_threshold}, triggering learn()")
            try:
                self.learn()
                self.save(f"models_ppo/{self.name}")
            except Exception as e:
                print(f"[ERROR] Learn failed in auto train: {e}")
        # print(f"[Store] state_size = {len(state)}, action={action}, log_prob={log_prob:.4f}, value={value:.4f}, reward={reward:.4f}, state = {state}, next_state = {next_state}")


    def finish_trajectory(self):
        rewards = self.buffer['rewards']
        values = self.buffer['values'] + [0.0]
        dones = self.buffer['dones']
        advantages = []
        gae = 0

        for t in reversed(range(len(rewards))):
            delta = rewards[t] + self.gamma * values[t+1] * (1 - dones[t]) - values[t]
            gae = delta + self.gamma * self.gae_lambda * (1 - dones[t]) * gae
            advantages.insert(0, gae)

        returns = [adv + val for adv, val in zip(advantages, values[:-1])]
        advantages = torch.FloatTensor(advantages)
        returns = torch.FloatTensor(returns)
        advantages = normalize_tensor(advantages)
        # returns = normalize_tensor(returns)
        # print('advantages', advantages)
        # print('returns', returns)

        self.buffer['advantages'] = advantages
        self.buffer['returns'] = returns

    def update(self):
        states = torch.FloatTensor(self.buffer['states'])
        actions = torch.LongTensor(self.buffer['actions'])
        old_log_probs = torch.FloatTensor(self.buffer['log_probs'])
        advantages = torch.FloatTensor(self.buffer['advantages'])
        returns = torch.FloatTensor(self.buffer['returns'])

        for _ in range(self.update_epochs):
            logits, values = self.policy(states)
            # logits = torch.clamp(logits, -20, 20)
            dist = torch.distributions.Categorical(logits=logits)
            new_log_probs = dist.log_prob(actions)
            entropy = dist.entropy()

            ratio = (new_log_probs - old_log_probs).exp()

            if torch.isnan(ratio).any() or torch.isinf(ratio).any():
                print("ratio contains NaN or inf!")
                print("logits:", logits)
                print("new_log_probs:", new_log_probs)
                print("old_log_probs:", old_log_probs)
                print("ratio:", ratio)
                print("advantages:", advantages)
                raise ValueError("ratio NaN detected!")

            surrogate1 = ratio * advantages # advantages > 0 则表示动作比平均表现好，vice versa, ratio > 1 则表示这个动作变得更可能，<1 表示变得不可能
            surrogate2 = torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps) * advantages
            policy_loss = -torch.min(surrogate1, surrogate2).mean()
            value_loss = nn.MSELoss()(values.squeeze(), returns)
            # print("policy_loss:", policy_loss)
            # print("value_loss:", value_loss)
            entropy_bonus = entropy.mean()
            loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy_bonus

            if torch.isnan(loss):
                print("Loss is NaN!")
                print("policy_loss:", policy_loss)
                print("value_loss:", value_loss)
                print("entropy_bonus:", entropy_bonus)
                raise ValueError("Loss is NaN")

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            # Logging
            self.train_log['policy_loss'].append(policy_loss.item())
            self.train_log['value_loss'].append(value_loss.item())
            self.train_log['entropy'].append(entropy_bonus.item())

    def learn(self):
        if len(self.buffer['rewards']) == 0:
            return
        self.finish_trajectory()
        self.update()
        self.reset_buffer()

    def reset_buffer(self):
        for key in self.buffer:
            self.buffer[key] = []

    def save(self, path):
        torch.save(self.policy.state_dict(), path)

    def load(self, path):
        self.policy.load_state_dict(torch.load(path))
        self.policy.eval()

    def plot_training_curve(self):
        import matplotlib.pyplot as plt

        iterations = list(range(len(self.train_log['policy_loss'])))

        # Plot 1: Policy Loss
        plt.figure()
        plt.plot(iterations, self.train_log['policy_loss'], label='Policy Loss', color='blue')
        plt.xlabel("Training Iteration")
        plt.ylabel("Policy Loss")
        plt.title("PPO - Policy Loss")
        plt.grid(True)
        plt.tight_layout()
        plt.show()

        # Plot 2: Value Loss
        plt.figure()
        plt.plot(iterations, self.train_log['value_loss'], label='Value Loss', color='orange')
        plt.xlabel("Training Iteration")
        plt.ylabel("Value Loss")
        plt.title("PPO - Value Loss")
        plt.grid(True)
        plt.tight_layout()
        plt.show()

        # Plot 3: Entropy
        plt.figure()
        plt.plot(iterations, self.train_log['entropy'], label='Entropy', color='green')
        plt.xlabel("Training Iteration")
        plt.ylabel("Entropy")
        plt.title("PPO - Entropy")
        plt.grid(True)
        plt.tight_layout()
        plt.show()

