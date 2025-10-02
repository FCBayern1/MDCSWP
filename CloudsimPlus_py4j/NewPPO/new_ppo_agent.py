import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np

from PPOActorCritic import PPOActorCritic
from PPOActorCritic_Simple import PPOActorCriticSimple, PPOActorCriticMedium
import matplotlib

matplotlib.use('Agg')


def normalize_tensor(x):
    if torch.isnan(x).any():
        print("!!!NaN:", x)

    std = x.std()
    mean = x.mean()

    if torch.isnan(std) or std < 1e-8:
        return torch.zeros_like(x)

    normalized = (x - mean) / (std + 1e-8)

    return torch.clamp(normalized, -5.0, 5.0)


class PPOAgent:
    def __init__(self, name, state_dim, action_dim, gamma=0.99, clip_eps=0.1,
                 update_epochs=10, lr=3e-4, gae_lambda=0.95, value_coef=0.5, entropy_coef=0.01, train_threshold=2048,
                 max_grad_norm=0.5, device=None, network_type='simple'):
        self.name = name
        self.gamma = gamma  # discount factor
        self.clip_eps = clip_eps  # clip factors, prevent the policy upgrading too fast, control the ratio between [1-e, 1+e]
        self.update_epochs = update_epochs  # Iteration number of the buffer
        self.gae_lambda = gae_lambda  # The weight coefficient λ of GAE is the moderating factor for balancing bias-variance
        self.value_coef = value_coef  # The loss weight coefficient of Critic
        self.entropy_coef = entropy_coef  # The entropy reward coefficient (encouraging strategy exploration) is often 0.01 to 0.001
        self.max_grad_norm = max_grad_norm

        # Setup device (GPU/CPU)
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = device

        # Choose network architecture
        self.network_type = network_type
        if network_type == 'simple':
            self.policy = PPOActorCriticSimple(state_dim, action_dim, hidden_dim=64).to(self.device)
            print(f"[{self.name}] Using SIMPLE network (Fast) on {self.device}")
        elif network_type == 'medium':
            self.policy = PPOActorCriticMedium(state_dim, action_dim, hidden_dim=128).to(self.device)
            print(f"[{self.name}] Using MEDIUM network (Balanced) on {self.device}")
        elif network_type == 'complex':
            self.policy = PPOActorCritic(state_dim, action_dim).to(self.device)
            print(f"[{self.name}] Using COMPLEX network (LSTM) on {self.device}")
        else:
            raise ValueError(f"Unknown network_type: {network_type}. Choose 'simple', 'medium', or 'complex'")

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

        # LSTM hidden state
        self.hidden = None

    def select_action(self, state):
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)  # Move to device
        with torch.no_grad():
            # Fix: unpack all 3 values
            logits, value, _ = self.policy(state_tensor)  # Added underscore for hidden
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
                self.save(f"model_ppo/{self.name}")
            except Exception as e:
                print(f"[ERROR] Learn failed in auto train: {e}")

    def finish_trajectory(self):
        rewards = self.buffer['rewards']
        values = self.buffer['values'] + [0.0]
        dones = self.buffer['dones']
        advantages = []
        gae = 0

        for t in reversed(range(len(rewards))):
            delta = rewards[t] + self.gamma * values[t + 1] * (1 - dones[t]) - values[t]
            gae = delta + self.gamma * self.gae_lambda * (1 - dones[t]) * gae
            advantages.insert(0, gae)

        returns = [adv + val for adv, val in zip(advantages, values[:-1])]
        advantages = torch.FloatTensor(advantages)
        returns = torch.FloatTensor(returns)

        advantages = normalize_tensor(advantages)

        returns_mean = returns.mean()
        returns_std = returns.std()
        if returns_std > 1e-8:
            returns = (returns - returns_mean) / (returns_std + 1e-8)

        self.buffer['advantages'] = advantages
        self.buffer['returns'] = returns

    def update(self):
        states = torch.FloatTensor(self.buffer['states']).to(self.device)
        actions = torch.LongTensor(self.buffer['actions']).to(self.device)
        old_log_probs = torch.FloatTensor(self.buffer['log_probs']).to(self.device)
        advantages = torch.FloatTensor(self.buffer['advantages']).to(self.device)
        returns = torch.FloatTensor(self.buffer['returns']).to(self.device)

        for _ in range(self.update_epochs):
            # For training, we don't use LSTM hidden states (process full sequences)
            logits, values, _ = self.policy(states)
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

            surrogate1 = ratio * advantages
            surrogate2 = torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps) * advantages
            policy_loss = -torch.min(surrogate1, surrogate2).mean()
            value_loss = nn.MSELoss()(values.squeeze(), returns)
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
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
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

    def reset_hidden(self):
        """Reset LSTM hidden state for new episode"""
        self.hidden = None

    def save(self, path):
        torch.save(self.policy.state_dict(), path)

    def load(self, path):
        # Load with proper device mapping
        state_dict = torch.load(path, map_location=self.device)
        self.policy.load_state_dict(state_dict)
        self.policy.eval()

    def get_parameters(self):
        return {k: v.cpu().clone() for k, v in self.policy.state_dict().items()}

    def set_parameters(self, param_dict):
        try:
            # Move parameters to the correct device
            device_param_dict = {k: v.to(self.device) for k, v in param_dict.items()}
            self.policy.load_state_dict(device_param_dict)
        except Exception as e:
            print(f"[ERROR] Failed to load parameters: {e}")

    def get_recent_losses(self, window=100):
        """get the average loss of last window"""
        result = {}
        if len(self.train_log['policy_loss']) > 0:
            recent_policy = self.train_log['policy_loss'][-window:]
            recent_value = self.train_log['value_loss'][-window:]
            recent_entropy = self.train_log['entropy'][-window:]

            result['policy_loss'] = np.mean(recent_policy) if recent_policy else 0
            result['value_loss'] = np.mean(recent_value) if recent_value else 0
            result['entropy'] = np.mean(recent_entropy) if recent_entropy else 0
            result['num_updates'] = len(self.train_log['policy_loss'])
        else:
            result = {'policy_loss': 0, 'value_loss': 0, 'entropy': 0, 'num_updates': 0}

        return result

    def get_all_train_logs(self):
        return {
            'policy_loss': list(self.train_log['policy_loss']),
            'value_loss': list(self.train_log['value_loss']),
            'entropy': list(self.train_log['entropy'])
        }

    def reset_train_logs(self):
        self.train_log = {
            'policy_loss': [],
            'value_loss': [],
            'entropy': [],
        }

    def plot_training_curve(self):
        if len(self.train_log['policy_loss']) == 0:
            print(f"No training data for {self.name}")
            return

        iterations = list(range(len(self.train_log['policy_loss'])))

        fig, axes = plt.subplots(3, 1, figsize=(10, 12))
        fig.suptitle(f'{self.name} Training Curves', fontsize=16)

        # Plot 1: Policy Loss
        axes[0].plot(iterations, self.train_log['policy_loss'], label='Policy Loss', color='blue', alpha=0.6)
        if len(iterations) > 20:
            window = min(100, len(iterations) // 10)
            policy_ma = np.convolve(self.train_log['policy_loss'], np.ones(window) / window, mode='valid')
            axes[0].plot(range(window - 1, len(iterations)), policy_ma, color='darkblue', linewidth=2,
                         label=f'MA({window})')
        axes[0].set_xlabel("Training Iteration")
        axes[0].set_ylabel("Policy Loss")
        axes[0].set_title("PPO - Policy Loss")
        axes[0].grid(True, alpha=0.3)
        axes[0].legend()

        # Plot 2: Value Loss
        axes[1].plot(iterations, self.train_log['value_loss'], label='Value Loss', color='orange', alpha=0.6)
        if len(iterations) > 20:
            value_ma = np.convolve(self.train_log['value_loss'], np.ones(window) / window, mode='valid')
            axes[1].plot(range(window - 1, len(iterations)), value_ma, color='darkorange', linewidth=2,
                         label=f'MA({window})')
        axes[1].set_xlabel("Training Iteration")
        axes[1].set_ylabel("Value Loss")
        axes[1].set_title("PPO - Value Loss")
        axes[1].grid(True, alpha=0.3)
        axes[1].legend()

        # Plot 3: Entropy
        axes[2].plot(iterations, self.train_log['entropy'], label='Entropy', color='green', alpha=0.6)
        if len(iterations) > 20:
            entropy_ma = np.convolve(self.train_log['entropy'], np.ones(window) / window, mode='valid')
            axes[2].plot(range(window - 1, len(iterations)), entropy_ma, color='darkgreen', linewidth=2,
                         label=f'MA({window})')
        axes[2].set_xlabel("Training Iteration")
        axes[2].set_ylabel("Entropy")
        axes[2].set_title("PPO - Entropy")
        axes[2].grid(True, alpha=0.3)
        axes[2].legend()

        plt.tight_layout()
        plt.savefig(f'metrics/{self.name}_training_curves.png', dpi=300, bbox_inches='tight')
        plt.show()