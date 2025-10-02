import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class PPOActorCriticSimple(nn.Module):
    """
    简化版PPO Actor-Critic网络
    - 移除LSTM，使用简单的MLP
    - 减少层数和参数
    - 更快的前向传播
    """
    def __init__(self, state_dim, action_dim, hidden_dim=64):
        super(PPOActorCriticSimple, self).__init__()

        self.hidden_dim = hidden_dim

        # 简化的特征提取网络 - 只有2层
        self.feature_net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )

        # 分离的Actor和Critic头
        self.actor = nn.Linear(hidden_dim, action_dim)
        self.critic = nn.Linear(hidden_dim, 1)

        # 简化的权重初始化
        self._initialize_weights()

    def _initialize_weights(self):
        """简化的权重初始化"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.constant_(m.bias, 0)

        # Actor头使用小的初始化
        nn.init.orthogonal_(self.actor.weight, gain=0.01)
        nn.init.constant_(self.actor.bias, 0)

    def forward(self, state, hidden=None):
        """
        前向传播 - 无LSTM，直接MLP
        """
        # 如果输入是3D (batch, seq, features)，取最后一步
        if state.dim() == 3:
            state = state[:, -1, :]  # [batch, features]
        elif state.dim() == 2 and state.size(0) == 1:
            state = state.squeeze(0)  # [features]

        # 特征提取
        features = self.feature_net(state)

        # Actor和Critic输出
        logits = self.actor(features)
        value = self.critic(features)

        if value.dim() > 0:
            value = value.squeeze(-1)

        return logits, value, None  # hidden始终为None（无状态）

    def act(self, state, hidden=None):
        """动作选择"""
        with torch.no_grad():
            logits, value, _ = self.forward(state, hidden)

            if logits.dim() > 1:
                logits = logits.squeeze(0)
            if isinstance(value, torch.Tensor) and value.dim() > 0:
                value = value.item()

            dist = torch.distributions.Categorical(logits=logits)
            action = dist.sample()
            log_prob = dist.log_prob(action)

        return action.item(), log_prob.item(), value, None

    def evaluate(self, states, actions, hidden=None):
        """评估状态-动作对"""
        logits, values, _ = self.forward(states, hidden)

        dist = torch.distributions.Categorical(logits=logits)
        log_probs = dist.log_prob(actions)
        entropy = dist.entropy()

        return log_probs, entropy, values


class PPOActorCriticMedium(nn.Module):
    """
    中等复杂度版本 - 保持一些表达能力但简化结构
    """
    def __init__(self, state_dim, action_dim, hidden_dim=128):
        super(PPOActorCriticMedium, self).__init__()

        self.hidden_dim = hidden_dim

        # 3层网络但无LayerNorm
        self.shared_net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU()
        )

        # 分离头
        self.actor = nn.Linear(hidden_dim // 2, action_dim)
        self.critic = nn.Linear(hidden_dim // 2, 1)

        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.constant_(m.bias, 0)

        nn.init.orthogonal_(self.actor.weight, gain=0.01)
        nn.init.constant_(self.actor.bias, 0)

    def forward(self, state, hidden=None):
        if state.dim() == 3:
            state = state[:, -1, :]
        elif state.dim() == 2 and state.size(0) == 1:
            state = state.squeeze(0)

        features = self.shared_net(state)
        logits = self.actor(features)
        value = self.critic(features).squeeze(-1)

        return logits, value, None

    def act(self, state, hidden=None):
        with torch.no_grad():
            logits, value, _ = self.forward(state, hidden)

            if logits.dim() > 1:
                logits = logits.squeeze(0)
            if isinstance(value, torch.Tensor) and value.dim() > 0:
                value = value.item()

            dist = torch.distributions.Categorical(logits=logits)
            action = dist.sample()
            log_prob = dist.log_prob(action)

        return action.item(), log_prob.item(), value, None

    def evaluate(self, states, actions, hidden=None):
        logits, values, _ = self.forward(states, hidden)

        dist = torch.distributions.Categorical(logits=logits)
        log_probs = dist.log_prob(actions)
        entropy = dist.entropy()

        return log_probs, entropy, values