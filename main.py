import gymnasium as gym
import torch
import torch.nn as nn
import torch.optim as optim
import os

from src.config import (
    ENV_NAME, GAMMA, EPSILON_START, EPSILON_DECAY, EPSILON_MIN,
    LR, EPISODES, DEVICE
)
from src.model import QNetwork
from src.agent import DQNAgent

def train():
    # 1. Configuración del entorno
    env = gym.make(ENV_NAME)
    state_size = env.observation_space.shape[0]
    action_size = env.action_space.n

    # 2. Inicialización
    model = QNetwork(state_size, action_size).to(DEVICE)
    agent = DQNAgent(state_size, action_size, model, env.action_space)
    
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)

    epsilon = EPSILON_START
    print(f"Iniciando entrenamiento en {ENV_NAME} ({DEVICE})...")

    for episode in range(EPISODES):
        reset_result = env.reset()
        state = reset_result[0] if isinstance(reset_result, tuple) else reset_result
        
        done = False
        total_reward = 0
        
        while not done:
            action = agent.act(state, epsilon)
            
            step_result = env.step(action)
            
            if len(step_result) == 5:
                next_state, reward, terminated, truncated, _ = step_result
                done = terminated or truncated
            else:
                next_state, reward, done, _ = step_result
                terminated = done
                truncated = False

            if done and not truncated:
                 if terminated:
                    reward = -10
            
            total_reward += reward

            # Preparar tensores
            state_t = torch.FloatTensor(state).unsqueeze(0).to(DEVICE)
            next_state_t = torch.FloatTensor(next_state).unsqueeze(0).to(DEVICE)
            reward_t = torch.tensor(reward, device=DEVICE)

            # Q-Learning update
            q_values = model(state_t)
            q_value = q_values[0, action]

            with torch.no_grad():
                max_next_q = torch.max(model(next_state_t))
                target = reward_t + GAMMA * max_next_q * (1 - int(terminated))
            
            loss = criterion(q_value, target)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            state = next_state
        
        if epsilon > EPSILON_MIN:
            epsilon *= EPSILON_DECAY
            
        if (episode + 1) % 10 == 0:
            print(f"Episodio {episode + 1}/{EPISODES}, Recompensa Total: {total_reward}, Epsilon: {epsilon:.4f}")

    print("Entrenamiento finalizado.")
    env.close()

    # Guardar modelo
    if not os.path.exists("models"):
        os.makedirs("models")
    torch.save(model.state_dict(), "models/dqn_cartpole.pth")
    print("Modelo guardado en models/dqn_cartpole.pth")

if __name__ == "__main__":
    train()
