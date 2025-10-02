import torch
import torch.nn as nn
import torch.nn.functional as F

class PPOActorCritic(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=128):
        super(PPOActorCritic, self).__init__()

        # Shared layers, they can extract the state features
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim)

        # Actor head: outputs logits over actions (logits are the logarithmic action probability)
        self.actor = nn.Linear(hidden_dim, action_dim)

        # Critic head: outputs value estimate
        self.critic = nn.Linear(hidden_dim, 1)

    def forward(self, state):
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))

        logits = self.actor(x)
        logits = torch.clamp(logits, -20, 20)
        value = self.critic(x).squeeze()

        return logits, value #LOGITS is for building categorical and further getting the action, VALUE is for providing state-value function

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
