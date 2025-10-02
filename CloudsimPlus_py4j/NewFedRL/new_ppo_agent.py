import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np

from PPOActorCritic import PPOActorCritic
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


class RewardNormalizer:
    """Running statistics for reward normalization"""

    def __init__(self, gamma=0.99):
        self.gamma = gamma
        self.running_mean = 0
        self.running_var = 1
        self.count = 0

    def update(self, rewards):
        """Update running statistics"""
        if len(rewards) == 0:
            return

        batch_mean = np.mean(rewards)
        batch_var = np.var(rewards)
        batch_count = len(rewards)

        if self.count == 0:
            self.running_mean = batch_mean
            self.running_var = batch_var
            self.count = batch_count
        else:
            delta = batch_mean - self.running_mean
            tot_count = self.count + batch_count

            self.running_mean += delta * batch_count / tot_count
            m_a = self.running_var * self.count
            m_b = batch_var * batch_count
            M2 = m_a + m_b + delta ** 2 * self.count * batch_count / tot_count
            self.running_var = M2 / tot_count
            self.count = tot_count

    def normalize(self, rewards):
        """Normalize rewards"""
        if self.count < 2:
            return rewards
        return (rewards - self.running_mean) / (np.sqrt(self.running_var) + 1e-8)


class PPOAgent:
    def __init__(self, name, state_dim, action_dim, gamma=0.99, clip_eps=0.1,
                 update_epochs=10, lr=3e-4, gae_lambda=0.95, value_coef=0.5,
                 entropy_coef=0.01, train_threshold=512, max_grad_norm=0.5, device=None):
        self.name = name
        self.gamma = gamma
        self.clip_eps = clip_eps
        self.update_epochs = update_epochs
        self.gae_lambda = gae_lambda
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.max_grad_norm = max_grad_norm
        self.train_threshold = train_threshold

        # Setup device (GPU/CPU)
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = device
        print(f"[{self.name}] Using device: {self.device}")

        self.policy = PPOActorCritic(state_dim, action_dim).to(self.device)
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

        # LSTM hidden state
        self.hidden = None

        # Reward normalizer
        self.reward_normalizer = RewardNormalizer(gamma)

        # Training statistics
        self.total_steps = 0
        self.training_count = 0

    def select_action(self, state):
        """Select action with LSTM hidden state management"""
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)  # Move to device
        with torch.no_grad():
            # Use and update hidden state
            logits, value, self.hidden = self.policy(state_tensor, self.hidden)
            logits = torch.clamp(logits, -20, 20)
            dist = torch.distributions.Categorical(logits=logits)
            action = dist.sample()
            log_prob = dist.log_prob(action)
        return action.item(), log_prob.item(), value.item()

    def reset_hidden(self):
        """Reset LSTM hidden state for new episode"""
        self.hidden = self.policy.get_initial_hidden(batch_size=1)
        # Move hidden state to the same device as the model
        self.hidden = (self.hidden[0].to(self.device), self.hidden[1].to(self.device))

    def store_transition(self, state, action, reward, next_state, done, log_prob, value):
        """Store transition and trigger training when threshold reached"""
        self.buffer['states'].append(state)
        self.buffer['actions'].append(action)
        self.buffer['log_probs'].append(log_prob)
        self.buffer['rewards'].append(reward)
        self.buffer['values'].append(value)
        self.buffer['dones'].append(done)
        self.buffer['next_states'].append(next_state)

        self.total_steps += 1

        # 检查是否需要训练
        should_train = False
        buffer_size = len(self.buffer['rewards'])

        if buffer_size >= self.train_threshold:
            should_train = True
            print(f"[{self.name}] Threshold reached: {buffer_size}/{self.train_threshold}")

        # 情况2: Episode结束且有足够数据
        elif done and buffer_size >= self.train_threshold // 4:
            should_train = True
            print(f"[{self.name}] Episode done with {buffer_size} experiences")

        # 情况3: 防止buffer过大（安全机制）
        elif buffer_size >= self.train_threshold * 2:
            should_train = True
            print(f"[{self.name}] Buffer overflow protection: {buffer_size}")

        if should_train:
            self.learn()
            self.save(f"model_ppo/{self.name}")

    def finish_trajectory(self):
        """Calculate returns and advantages with proper value bootstrapping"""
        rewards = self.buffer['rewards']
        values = self.buffer['values'].copy()  # 复制以避免修改原数据
        dones = self.buffer['dones']
        next_states = self.buffer['next_states']

        # Normalize rewards
        rewards_array = np.array(rewards)
        self.reward_normalizer.update(rewards_array)
        normalized_rewards = self.reward_normalizer.normalize(rewards_array)

        # 计算最终value（关键：正确处理bootstrap）
        if len(next_states) > 0:
            last_done = dones[-1]
            if not last_done:
                # Episode未结束，需要bootstrap
                last_state = torch.FloatTensor(next_states[-1]).unsqueeze(0).to(self.device)
                with torch.no_grad():
                    # 注意：这里不使用LSTM hidden state，因为我们在处理整个buffer
                    _, last_value, _ = self.policy(last_state, None)
                    values.append(last_value.item())
            else:
                # Episode已结束
                values.append(0.0)
        else:
            values.append(0.0)

        # 计算GAE
        advantages = []
        gae = 0

        for t in reversed(range(len(rewards))):
            # 使用normalized rewards
            delta = normalized_rewards[t] + self.gamma * values[t + 1] * (1 - dones[t]) - values[t]
            gae = delta + self.gamma * self.gae_lambda * (1 - dones[t]) * gae
            advantages.insert(0, gae)

        # 计算returns
        returns = [adv + val for adv, val in zip(advantages, values[:-1])]

        # 转换为tensor
        advantages = torch.FloatTensor(advantages).to(self.device)
        returns = torch.FloatTensor(returns).to(self.device)

        # Normalize advantages
        advantages = normalize_tensor(advantages)

        # Normalize returns
        returns_mean = returns.mean()
        returns_std = returns.std()
        if returns_std > 1e-8:
            returns = (returns - returns_mean) / (returns_std + 1e-8)

        self.buffer['advantages'] = advantages
        self.buffer['returns'] = returns

    def update(self):
        """PPO update"""
        states = torch.FloatTensor(self.buffer['states']).to(self.device)
        actions = torch.LongTensor(self.buffer['actions']).to(self.device)
        old_log_probs = torch.FloatTensor(self.buffer['log_probs']).to(self.device)
        advantages = self.buffer['advantages']
        returns = self.buffer['returns']

        # Mini-batch training
        batch_size = min(64, len(states))
        indices = np.arange(len(states))

        for _ in range(self.update_epochs):
            # Shuffle for each epoch
            np.random.shuffle(indices)

            for start in range(0, len(states), batch_size):
                end = min(start + batch_size, len(states))
                batch_indices = indices[start:end]

                batch_states = states[batch_indices]
                batch_actions = actions[batch_indices]
                batch_old_log_probs = old_log_probs[batch_indices]
                batch_advantages = advantages[batch_indices]
                batch_returns = returns[batch_indices]

                # Forward pass (no LSTM hidden for training)
                logits, values, _ = self.policy(batch_states, None)
                dist = torch.distributions.Categorical(logits=logits)
                new_log_probs = dist.log_prob(batch_actions)
                entropy = dist.entropy()

                # PPO loss
                ratio = (new_log_probs - batch_old_log_probs).exp()

                if torch.isnan(ratio).any() or torch.isinf(ratio).any():
                    print(f"[{self.name}] Invalid ratio detected, skipping batch")
                    continue

                surrogate1 = ratio * batch_advantages
                surrogate2 = torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps) * batch_advantages
                policy_loss = -torch.min(surrogate1, surrogate2).mean()
                value_loss = nn.MSELoss()(values.squeeze(), batch_returns)
                entropy_bonus = entropy.mean()
                loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy_bonus

                if torch.isnan(loss):
                    print(f"[{self.name}] Loss is NaN, skipping batch")
                    continue

                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.optimizer.step()

                # Logging
                self.train_log['policy_loss'].append(policy_loss.item())
                self.train_log['value_loss'].append(value_loss.item())
                self.train_log['entropy'].append(entropy_bonus.item())

    def learn(self):
        """Main learning function"""
        if len(self.buffer['rewards']) == 0:
            return

        self.training_count += 1
        buffer_size = len(self.buffer['rewards'])

        print(f"[{self.name}] Training #{self.training_count} with {buffer_size} experiences")

        self.finish_trajectory()
        self.update()
        self.reset_buffer()

        # Reset LSTM hidden state after training
        self.reset_hidden()

    def reset_buffer(self):
        """Clear experience buffer"""
        for key in self.buffer:
            if key not in ['advantages', 'returns']:  # 这些是计算得出的
                self.buffer[key] = []

    def episode_ended(self):
        """Called at episode end - only reset hidden state"""
        # Reset LSTM hidden state for new episode
        self.reset_hidden()

        # 如果还有未训练的数据且足够多，可以训练
        if len(self.buffer['rewards']) >= self.train_threshold // 4:
            print(f"[{self.name}] Episode end: training with remaining {len(self.buffer['rewards'])} experiences")
            self.learn()

    def save(self, path):
        torch.save(self.policy.state_dict(), path)

    def load(self, path):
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
        """Get average loss of last window"""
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