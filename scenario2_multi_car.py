import pygame
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random
from collections import deque
import math
import os
from gui_utils import PerformanceMetrics, PerformanceDisplay, draw_road, create_car_sprite

# Initialize Pygame
pygame.init()

# Constants
SCREEN_WIDTH = 1024
SCREEN_HEIGHT = 768
LANE_WIDTH = 100
CAR_WIDTH = 70
CAR_HEIGHT = 120
ROAD_MARGIN = 150

# Colors
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
RED = (255, 0, 0)
GREEN = (0, 255, 0)
BLUE = (0, 0, 255)
YELLOW = (255, 255, 0)
GRAY = (128, 128, 128)
ROAD_COLOR = (50, 50, 50)
GRASS_COLOR = (34, 139, 34)

class DQN(nn.Module):
    def __init__(self, input_size, output_size):
        super(DQN, self).__init__()
        self.fc1 = nn.Linear(input_size, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, output_size)
        
    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)

class Environment:
    def __init__(self):
        self.screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
        pygame.display.set_caption("Scenario 2: Multi-Car Overtaking")
        
        self.reset()
        
        # Create car sprites
        self.ego_car_img = create_car_sprite(CAR_WIDTH, CAR_HEIGHT, BLUE)
        self.front_car_img = create_car_sprite(CAR_WIDTH, CAR_HEIGHT, RED)
        self.other_car_img = create_car_sprite(CAR_WIDTH, CAR_HEIGHT, YELLOW)
        
        # Initialize performance tracking
        self.metrics = PerformanceMetrics()
        self.display = PerformanceDisplay(SCREEN_WIDTH, SCREEN_HEIGHT)
        self.font = pygame.font.Font(None, 40)
        
    def reset(self):
        self.ego_x = ROAD_MARGIN + LANE_WIDTH/2 - CAR_WIDTH/2
        self.ego_y = SCREEN_HEIGHT - 150
        self.front_car_x = ROAD_MARGIN + LANE_WIDTH/2 - CAR_WIDTH/2
        self.front_car_y = SCREEN_HEIGHT - 400
        self.other_car_x = ROAD_MARGIN + LANE_WIDTH*1.5 - CAR_WIDTH/2
        self.other_car_y = SCREEN_HEIGHT - 600
        
        self.ego_speed = 5
        self.front_car_speed = 3  # Constant speed
        self.other_car_speed = 2  # Constant speed
        self.ego_lane = 0  # 0 for left lane, 1 for right lane
        
        return self.get_state()
        
    def get_state(self):
        return np.array([
            self.ego_x, self.ego_y, 
            self.front_car_x, self.front_car_y,
            self.other_car_x, self.other_car_y,
            self.ego_speed, self.ego_lane
        ])
    
    def check_collision(self):
        # Check collision with front car
        if (abs(self.ego_x - self.front_car_x) < CAR_WIDTH and 
            abs(self.ego_y - self.front_car_y) < CAR_HEIGHT * 0.8):
            return True
            
        # Check collision with other car
        if (abs(self.ego_x - self.other_car_x) < CAR_WIDTH and 
            abs(self.ego_y - self.other_car_y) < CAR_HEIGHT * 0.8):
            return True
            
        return False
    
    def step(self, action):
        reward = 0
        done = False
        success = False
        
        # Handle actions
        if action == 1 and self.ego_lane == 1:  # Change to left lane
            self.ego_x = ROAD_MARGIN + LANE_WIDTH/2 - CAR_WIDTH/2
            self.ego_lane = 0
        elif action == 2 and self.ego_lane == 0:  # Change to right lane
            self.ego_x = ROAD_MARGIN + LANE_WIDTH*1.5 - CAR_WIDTH/2
            self.ego_lane = 1
        elif action == 3:  # Speed up
            self.ego_speed = min(self.ego_speed + 1, 8)
        elif action == 4:  # Slow down
            self.ego_speed = max(self.ego_speed - 1, 2)
            
        # Update positions
        self.ego_y -= self.ego_speed
        self.front_car_y -= self.front_car_speed
        self.other_car_y -= self.other_car_speed
        
        # Check if cars are off screen
        if self.front_car_y < -CAR_HEIGHT:
            self.front_car_y = SCREEN_HEIGHT
        if self.other_car_y < -CAR_HEIGHT:
            self.other_car_y = SCREEN_HEIGHT
        if self.ego_y < -CAR_HEIGHT:
            self.ego_y = SCREEN_HEIGHT
            
        # Calculate reward
        if self.check_collision():
            reward = -100
            done = True
            self.metrics.increment_collision()
        elif self.ego_y < min(self.front_car_y, self.other_car_y):  # Successfully overtaken both cars
            reward = 100
            done = True
            success = True
        else:
            reward = -1  # Small negative reward to encourage faster completion
        
        # Update metrics
        self.metrics.update(reward, self.ego_speed, success)
        if done:
            self.metrics.increment_episode()
            
        return self.get_state(), reward, done
        
    def render(self):
        self.screen.fill(GRASS_COLOR)
        
        # Draw enhanced road
        draw_road(self.screen, SCREEN_WIDTH, SCREEN_HEIGHT, ROAD_MARGIN, LANE_WIDTH)
        
        # Draw cars
        self.screen.blit(self.ego_car_img, (self.ego_x, self.ego_y))
        self.screen.blit(self.front_car_img, (self.front_car_x, self.front_car_y))
        self.screen.blit(self.other_car_img, (self.other_car_x, self.other_car_y))
        
        # Draw performance metrics
        self.display.draw_metrics(self.screen, self.metrics, SCREEN_WIDTH - 290, 20)
        self.display.draw_graphs(self.screen, self.metrics)
        
        pygame.display.flip()

class DQNAgent:
    def __init__(self, state_size, action_size):
        self.state_size = state_size
        self.action_size = action_size
        self.memory = deque(maxlen=10000)
        self.gamma = 0.95
        self.epsilon = 1.0
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.995
        self.learning_rate = 0.001
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        self.model = DQN(state_size, action_size).to(self.device)
        self.target_model = DQN(state_size, action_size).to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate)
        
    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))
        
    def act(self, state):
        if random.random() < self.epsilon:
            return random.randrange(self.action_size)
        
        with torch.no_grad():
            state = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_values = self.model(state)
            return q_values.argmax().item()
            
    def replay(self, batch_size):
        if len(self.memory) < batch_size:
            return
            
        minibatch = random.sample(self.memory, batch_size)
        states = torch.FloatTensor([t[0] for t in minibatch]).to(self.device)
        actions = torch.LongTensor([t[1] for t in minibatch]).to(self.device)
        rewards = torch.FloatTensor([t[2] for t in minibatch]).to(self.device)
        next_states = torch.FloatTensor([t[3] for t in minibatch]).to(self.device)
        dones = torch.FloatTensor([t[4] for t in minibatch]).to(self.device)
        
        current_q_values = self.model(states).gather(1, actions.unsqueeze(1))
        next_q_values = self.target_model(next_states).max(1)[0].detach()
        target_q_values = rewards + (1 - dones) * self.gamma * next_q_values
        
        loss = nn.MSELoss()(current_q_values.squeeze(), target_q_values)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
    def update_target_model(self):
        self.target_model.load_state_dict(self.model.state_dict())
        
    def save_model(self, filename):
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'target_model_state_dict': self.target_model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
        }, filename)

def train():
    env = Environment()
    state_size = 8
    action_size = 5
    agent = DQNAgent(state_size, action_size)
    batch_size = 32
    episodes = 1000
    
    best_reward = -float('inf')
    
    for episode in range(episodes):
        state = env.reset()
        total_reward = 0
        done = False
        
        while not done:
            action = agent.act(state)
            next_state, reward, done = env.step(action)
            agent.remember(state, action, reward, next_state, done)
            state = next_state
            total_reward += reward
            
            if len(agent.memory) > batch_size:
                agent.replay(batch_size)
                
            env.render()
            pygame.time.delay(30)
            
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    return
                    
        agent.update_target_model()
        
        if agent.epsilon > agent.epsilon_min:
            agent.epsilon *= agent.epsilon_decay
            
        print(f"Episode: {episode+1}/{episodes}, Total Reward: {total_reward}, Epsilon: {agent.epsilon:.2f}")
        
        # Save best model
        if total_reward > best_reward:
            best_reward = total_reward
            agent.save_model('scenario2_model_best.pth')
            
        # Save checkpoint every 100 episodes
        if (episode + 1) % 100 == 0:
            agent.save_model(f'scenario2_checkpoint_{episode+1}.pth')

def test(model_path='scenario2_model_best.pth'):
    env = Environment()
    state_size = 8
    action_size = 5
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load model
    model = DQN(state_size, action_size).to(device)
    checkpoint = torch.load(model_path)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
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
            pygame.time.delay(30)  # Faster for better visualization
            
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    return
        
        print(f"Episode {episode + 1}: Total Reward = {total_reward}, Steps = {steps}")
    
    pygame.quit()

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "test":
        # If model path is provided, use it
        model_path = sys.argv[2] if len(sys.argv) > 2 else 'scenario2_model_best.pth'
        test(model_path)
    else:
        train()
