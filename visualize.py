import gymnasium as gym
import torch
import os

from src.config import ENV_NAME, DEVICE
from src.model import QNetwork
from src.agent import DQNAgent

def visualize():
    print("Iniciando prueba visual...")
    
    # Configuración
    env = gym.make(ENV_NAME, render_mode="human")
    state_size = env.observation_space.shape[0]
    action_size = env.action_space.n

    # Cargar modelo
    model = QNetwork(state_size, action_size).to(DEVICE)
    model_path = "models/dqn_cartpole.pth"
    
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=DEVICE))
        print(f"Modelo cargado desde {model_path}")
    else:
        print(f"ADVERTENCIA: No se encontró {model_path}. Se usará un modelo sin entrenar.")

    agent = DQNAgent(state_size, action_size, model, env.action_space)

    try:
        reset_result = env.reset()
        state = reset_result[0] if isinstance(reset_result, tuple) else reset_result
            
        done = False
        total_reward = 0
        
        while not done:
            action = agent.act(state, epsilon=0.0) # Epsilon 0 para explotar
            step_result = env.step(action)
            
            if len(step_result) == 5:
                next_state, reward, terminated, truncated, _ = step_result
                done = terminated or truncated
            else:
                next_state, reward, done, _ = step_result
                
            state = next_state
            total_reward += reward
            
        print(f"Recompensa en prueba: {total_reward}")
        env.close()
    except Exception as e:
        print(f"No se pudo visualizar: {e}")

if __name__ == "__main__":
    visualize()
