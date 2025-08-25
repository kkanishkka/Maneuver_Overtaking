import pygame
import torch
import numpy as np
from train_variable_speed import VariableSpeedEnvironment, DQN

def load_model(filename):
    state_size = 8
    action_size = 5
    model = DQN(state_size, action_size)
    
    checkpoint = torch.load(filename)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    return model

def test_model(model_path):
    env = VariableSpeedEnvironment()
    model = load_model(model_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    
    num_episodes = 10
    for episode in range(num_episodes):
        state = env.reset()
        total_reward = 0
        done = False
        steps = 0
        
        while not done:
            # Get action from model
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
            with torch.no_grad():
                q_values = model(state_tensor)
                action = q_values.argmax().item()
            
            # Take action
            next_state, reward, done = env.step(action)
            state = next_state
            total_reward += reward
            steps += 1
            
            # Render
            env.render()
            pygame.time.delay(50)  # Slower for better visualization
            
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    return
        
        print(f"Episode {episode + 1}: Total Reward = {total_reward}, Steps = {steps}")
    
    pygame.quit()

if __name__ == "__main__":
    model_path = "variable_speed_model_best.pth"  # Use the best model
    test_model(model_path)
