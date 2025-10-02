import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class PPOActorCritic(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=128):
        super(PPOActorCritic, self).__init__()

        # Deeper network with layer normalization
        self.fc1 = nn.Linear(state_dim, hidden_dim)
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
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.constant_(m.bias, 0)

        # Special initialization for output layers
        nn.init.orthogonal_(self.actor.weight, gain=0.01)
        nn.init.orthogonal_(self.critic.weight, gain=1.0)

    def forward(self, state):
        x = torch.relu(self.ln1(self.fc1(state)))
        x = torch.relu(self.ln2(self.fc2(x)))
        x = torch.relu(self.ln3(self.fc3(x)))

        logits = self.actor(x)
        value = self.critic(x).squeeze(-1)

        return logits, value

    def act(self, state):
        """Select an action based on the current policy."""
        logits, value = self.forward(state)
        dist = torch.distributions.Categorical(logits=logits)
        action = dist.sample()
        log_prob = dist.log_prob(action)
        return action.item(), log_prob, value # action.item for interaction, log_prob is for PPO loss, value is from Critic

    def evaluate(self, states, actions):
        """Evaluate log_probs, entropy, and value for a batch."""
        logits, values = self.forward(states)
        dist = torch.distributions.Categorical(logits=logits)

        log_probs = dist.log_prob(actions) # For importance ratio
        entropy = dist.entropy() # For policy exploration encouragement

        return log_probs, entropy, values.squeeze() # log_prob is for importance ratio, entropy is the exploring reward, values.squeeze() is V(s)

class RolloutBuffer:
    def __init__(self):
        self.states, self.actions, self.rewards = [], [], []
        self.next_states, self.dones, self.log_probs = [], [], []

    def add(self, s, a, r, s_, d, log_prob):
        self.states.append(s)
        self.actions.append(a)
        self.rewards.append(r)
        self.next_states.append(s_)
        self.dones.append(d)
        self.log_probs.append(log_prob)

    def clear(self):
        self.__init__()
