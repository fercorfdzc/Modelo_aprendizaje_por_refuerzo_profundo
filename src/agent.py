import torch
import random
import numpy as np
from src.config import DEVICE

class DQNAgent:
    def __init__(self, state_size, action_size, model, action_space):
        self.state_size = state_size
        self.action_size = action_size
        self.model = model.to(DEVICE)
        self.action_space = action_space

    def act(self, state, epsilon):
        """Selects an action based on epsilon-greedy policy."""
        if random.random() < epsilon:
            return self.action_space.sample()
        else:
            state_t = torch.FloatTensor(state).unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                q_values = self.model(state_t)
            return torch.argmax(q_values, dim=1).item()
