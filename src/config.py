import torch

# 1. Configuración del entorno
ENV_NAME = "CartPole-v1"

# 2. Hiperparámetros
GAMMA = 0.99
EPSILON_START = 1.0
EPSILON_DECAY = 0.995
EPSILON_MIN = 0.01
LR = 0.001
EPISODES = 300
BATCH_SIZE = 64 # Agregado por buena práctica, aunque el original no usaba replay buffer explícito en batch, pero es útil tenerlo.
                # El original hacía online learning (update por step). Mantendré eso por ahora.

# 3. Configuración de Dispositivo
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
