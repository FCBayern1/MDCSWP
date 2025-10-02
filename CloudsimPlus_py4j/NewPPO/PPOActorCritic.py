import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class PPOActorCritic(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=128, lstm_layers=2):
        super(PPOActorCritic, self).__init__()

        self.hidden_dim = hidden_dim
        self.lstm_layers = lstm_layers

        # Bidirectional LSTM
        self.lstm = nn.LSTM(input_size=state_dim,
                            hidden_size=hidden_dim,
                            num_layers=lstm_layers,
                            batch_first=True,
                            bidirectional=False,
                            dropout=0.5 if lstm_layers > 1 else 0.0)

        # Calculate LSTM output size
        lstm_output_size = hidden_dim  # unidirectional (bidirectional=False)

        # Deeper network with layer normalization
        # Fixed: fc1 now takes lstm_output_size as input
        self.fc1 = nn.Linear(lstm_output_size, hidden_dim)
        self.ln1 = nn.LayerNorm(hidden_dim)

        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim)

        self.fc3 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.ln3 = nn.LayerNorm(hidden_dim // 2)

        # Separate heads with proper initialization
        self.actor = nn.Linear(hidden_dim // 2, action_dim)
        self.critic = nn.Linear(hidden_dim // 2, 1)

        # Initialize weights
        self._initialize_weights()

    def _initialize_weights(self):
        # LSTM weight initialization
        for name, param in self.lstm.named_parameters():
            if 'weight_ih' in name:
                nn.init.xavier_uniform_(param)
            elif 'weight_hh' in name:
                nn.init.orthogonal_(param)
            elif 'bias' in name:
                nn.init.constant_(param, 0)
                n = param.size(0)
                param.data[n // 4:n // 2].fill_(1)

        # Initialise the fully connected layers
        for m in [self.fc1, self.fc2, self.fc3]:
            nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
            nn.init.constant_(m.bias, 0)

        # Initialise the actor and critic heads
        nn.init.orthogonal_(self.actor.weight, gain=0.01)
        nn.init.orthogonal_(self.critic.weight, gain=0.1)
        nn.init.constant_(self.actor.bias, 0)
        nn.init.constant_(self.critic.bias, 0)

    def forward(self, state, hidden=None):
        if state.dim() == 2:
            state = state.unsqueeze(0)  # [1, seq_len, state_dim]

        # LSTM forward
        lstm_out, hidden = self.lstm(state, hidden)

        # Get the last output
        if lstm_out.dim() == 3:
            last_output = lstm_out[:, -1, :]  # [batch_size, 2*hidden_dim]
        else:
            last_output = lstm_out[-1, :]  # [2*hidden_dim]

        # Pass through FC layers
        x = F.relu(self.ln1(self.fc1(last_output)))
        x = F.relu(self.ln2(self.fc2(x)))
        x = F.relu(self.ln3(self.fc3(x)))

        # Get actor and critic outputs
        logits = self.actor(x)
        value = self.critic(x).squeeze(-1)

        return logits, value, hidden

    def act(self, state, hidden=None):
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
        Evaluate a batch of state-action pairs
        states: [batch_size, seq_len, state_dim]
        actions: [batch_size]
        """
        logits, values, _ = self.forward(states, hidden)

        dist = torch.distributions.Categorical(logits=logits)
        log_probs = dist.log_prob(actions)
        entropy = dist.entropy()

        return log_probs, entropy, values

    def get_initial_hidden(self, batch_size=1):
        """Get initial hidden state for bidirectional LSTM"""
        # For bidirectional LSTM, num_directions = 2
        num_directions = 2
        h0 = torch.zeros(self.lstm_layers * num_directions, batch_size, self.hidden_dim)
        c0 = torch.zeros(self.lstm_layers * num_directions, batch_size, self.hidden_dim)
        return (h0, c0)