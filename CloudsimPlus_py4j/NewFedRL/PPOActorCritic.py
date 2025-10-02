import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class PPOActorCritic(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=128, lstm_layers=2):
        super(PPOActorCritic, self).__init__()

        self.hidden_dim = hidden_dim
        self.lstm_layers = lstm_layers

        self.lstm = nn.LSTM(input_size=state_dim,
                            hidden_size=hidden_dim,
                            num_layers=lstm_layers,
                            batch_first=True,
                            dropout=0.5 if lstm_layers > 1 else 0.0)

        lstm_output_size = hidden_dim

        self.fc1 = nn.Linear(lstm_output_size, hidden_dim)
        self.ln1 = nn.LayerNorm(hidden_dim)

        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim)

        self.fc3 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.ln3 = nn.LayerNorm(hidden_dim // 2)

        # Actor和Critic头
        self.actor = nn.Linear(hidden_dim // 2, action_dim)
        self.critic = nn.Linear(hidden_dim // 2, 1)

        # 初始化权重
        self._initialize_weights()

    def _initialize_weights(self):
        for name, param in self.lstm.named_parameters():
            if 'weight_ih' in name:
                nn.init.xavier_uniform_(param)
            elif 'weight_hh' in name:
                nn.init.orthogonal_(param)
            elif 'bias' in name:
                nn.init.constant_(param, 0)
                # LSTM的forget gate bias初始化为1
                n = param.size(0)
                param.data[n // 4:n // 2].fill_(1)

        for m in [self.fc1, self.fc2, self.fc3]:
            nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
            nn.init.constant_(m.bias, 0)

        nn.init.orthogonal_(self.actor.weight, gain=0.01)
        nn.init.orthogonal_(self.critic.weight, gain=0.1)
        nn.init.constant_(self.actor.bias, 0)
        nn.init.constant_(self.critic.bias, 0)

    def forward(self, state, hidden=None):
        """
        前向传播，支持不同维度的输入

        Args:
            state: 可以是 [state_dim], [batch_size, state_dim], 或 [batch_size, seq_len, state_dim]
            hidden: 可选的LSTM隐藏状态元组 (h0, c0)

        Returns:
            logits: 动作logits
            value: 状态价值
            hidden: 更新后的LSTM隐藏状态
        """
        original_shape = state.shape

        # 处理不同的输入维度
        if state.dim() == 1:
            # 单个状态向量: [state_dim] -> [1, 1, state_dim]
            state = state.unsqueeze(0).unsqueeze(0)
            batch_size = 1
            seq_len = 1
        elif state.dim() == 2:
            # 批量状态: [batch_size, state_dim] -> [batch_size, 1, state_dim]
            batch_size = state.shape[0]
            state = state.unsqueeze(1)
            seq_len = 1
        elif state.dim() == 3:
            # 完整序列: [batch_size, seq_len, state_dim]
            batch_size = state.shape[0]
            seq_len = state.shape[1]
        else:
            raise ValueError(f"Unexpected state dimension: {state.dim()}")

        if hidden is None:
            hidden = self.get_initial_hidden(batch_size)
            if state.is_cuda:
                hidden = (hidden[0].cuda(), hidden[1].cuda())

        lstm_out, hidden = self.lstm(state, hidden)

        if seq_len > 1:
            # 多个时间步：取最后一个
            last_output = lstm_out[:, -1, :]  # [batch_size, hidden_dim]
        else:
            # 单个时间步：压缩序列维度
            last_output = lstm_out.squeeze(1)  # [batch_size, hidden_dim]

        # 确保有正确的形状
        if last_output.dim() == 1:
            last_output = last_output.unsqueeze(0)

        # 通过全连接层
        x = F.relu(self.ln1(self.fc1(last_output)))
        x = F.relu(self.ln2(self.fc2(x)))
        x = F.relu(self.ln3(self.fc3(x)))

        # 获取actor和critic输出
        logits = self.actor(x)
        value = self.critic(x)

        # 根据原始输入形状调整输出
        if original_shape == torch.Size([state.shape[-1]]):
            # 原始输入是单个状态
            logits = logits.squeeze(0)
            value = value.squeeze()
        else:
            # 原始输入是批量
            value = value.squeeze(-1)

        return logits, value, hidden

    def act(self, state, hidden=None):
        """
        用于推理的动作选择（带隐藏状态跟踪）
        """
        with torch.no_grad():
            logits, value, new_hidden = self.forward(state, hidden)

            if logits.dim() > 1:
                logits = logits.squeeze(0)

            dist = torch.distributions.Categorical(logits=logits)
            action = dist.sample()
            log_prob = dist.log_prob(action)

        return action.item(), log_prob.item(), value.item(), new_hidden

    def evaluate(self, states, actions, hidden=None):
        """
        评估一批状态-动作对

        Args:
            states: [batch_size, seq_len, state_dim] 或 [batch_size, state_dim]
            actions: [batch_size]
            hidden: 可选的LSTM隐藏状态

        Returns:
            log_probs: 动作的对数概率
            entropy: 动作分布的熵
            values: 状态价值
        """
        # 确保states是3D
        if states.dim() == 2:
            states = states.unsqueeze(1)  # 添加序列维度

        logits, values, _ = self.forward(states, hidden)

        # 创建分布并计算log probs
        dist = torch.distributions.Categorical(logits=logits)

        # 确保actions有正确的形状
        if actions.dim() == 1 and logits.dim() == 2:
            # actions是[batch_size]，logits是[batch_size, action_dim]
            log_probs = dist.log_prob(actions)
        else:
            # 处理潜在的形状不匹配
            actions = actions.view(-1)
            log_probs = dist.log_prob(actions)

        entropy = dist.entropy()

        return log_probs, entropy, values

    def get_initial_hidden(self, batch_size=1):
        """获取单向LSTM的初始隐藏状态"""
        # 单向LSTM，num_directions = 1
        h0 = torch.zeros(self.lstm_layers, batch_size, self.hidden_dim)
        c0 = torch.zeros(self.lstm_layers, batch_size, self.hidden_dim)
        return (h0, c0)