import pygame
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random
from collections import deque
import math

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

class VariableSpeedEnvironment:
    def __init__(self):
        self.screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
        pygame.display.set_caption("Variable Speed Overtaking - Training")
        
        # Initialize positions
        self.reset()
        
        # Load and scale car images
        self.ego_car_img = pygame.Surface((CAR_WIDTH, CAR_HEIGHT))
        self.ego_car_img.fill(BLUE)
        self.front_car_img = pygame.Surface((CAR_WIDTH, CAR_HEIGHT))
        self.front_car_img.fill(RED)
        
        # Add car details
        for car in [self.ego_car_img, self.front_car_img]:
            pygame.draw.rect(car, BLACK, (0, 0, CAR_WIDTH, CAR_HEIGHT), 2)
            pygame.draw.rect(car, BLACK, (10, 20, CAR_WIDTH-20, 30))  # Windows
            pygame.draw.rect(car, BLACK, (10, CAR_HEIGHT-40, CAR_WIDTH-20, 20))  # Rear window
        
        self.font = pygame.font.Font(None, 36)
        
    def reset(self):
        self.ego_x = ROAD_MARGIN + LANE_WIDTH/2 - CAR_WIDTH/2
        self.ego_y = SCREEN_HEIGHT - 150
        self.front_car_x = ROAD_MARGIN + LANE_WIDTH/2 - CAR_WIDTH/2
        self.front_car_y = SCREEN_HEIGHT - 400
        
        self.ego_speed = 5
        # Front car starts with random speed between 2 and 4
        self.front_car_speed = random.uniform(2, 4)
        self.speed_change_timer = 0
        self.ego_lane = 0
        
        return self.get_state()
        
    def get_state(self):
        return np.array([
            self.ego_x, self.ego_y, 
            self.front_car_x, self.front_car_y,
            self.ego_speed, self.front_car_speed,
            self.ego_lane,
            (self.front_car_y - self.ego_y) / SCREEN_HEIGHT  # Normalized distance
        ])
    
    def check_collision(self):
        return (abs(self.ego_x - self.front_car_x) < CAR_WIDTH and 
                abs(self.ego_y - self.front_car_y) < CAR_HEIGHT * 0.8)
    
    def step(self, action):
        reward = 0
        done = False
        
        # Handle actions
        if action == 1 and self.ego_lane == 1:  # Change to left lane
            self.ego_x = ROAD_MARGIN + LANE_WIDTH/2 - CAR_WIDTH/2
            self.ego_lane = 0
        elif action == 2 and self.ego_lane == 0:  # Change to right lane
            self.ego_x = ROAD_MARGIN + LANE_WIDTH*1.5 - CAR_WIDTH/2
            self.ego_lane = 1
        elif action == 3:  # Speed up
            self.ego_speed = min(8, self.ego_speed + 0.5)
        elif action == 4:  # Slow down
            self.ego_speed = max(2, self.ego_speed - 0.5)
            
        # Update positions
        self.ego_y -= self.ego_speed
        self.front_car_y -= self.front_car_speed
        
        # Randomly vary front car speed
        self.speed_change_timer += 1
        if self.speed_change_timer >= 60:  # Change speed every ~2 seconds
            self.speed_change_timer = 0
            self.front_car_speed += random.uniform(-0.5, 0.5)
            self.front_car_speed = np.clip(self.front_car_speed, 2, 4)
            
        # Check collisions
        if self.check_collision():
            reward = -100
            done = True
            
        # Rewards
        distance = self.front_car_y - self.ego_y
        
        # Penalize unsafe distance
        if distance < CAR_HEIGHT * 1.5 and self.ego_lane == 0:
            reward -= 10
            
        # Reward for successful overtaking
        if self.ego_y < self.front_car_y - CAR_HEIGHT:
            if self.ego_lane == 1:  # Proper overtaking in right lane
                reward += 50
            else:
                reward += 20
                
        # Small penalty for lane changes
        if action in [1, 2]:
            reward -= 2
            
        # Reward for maintaining good speed relative to front car
        speed_diff = self.ego_speed - self.front_car_speed
        if 0.5 < speed_diff < 2:  # Good overtaking speed
            reward += 2
            
        # End episode conditions
        if self.ego_y < 0 or self.front_car_y < 0:
            done = True
            if self.ego_y < self.front_car_y:  # Successfully overtook
                reward += 100
            else:
                reward -= 50
                
        return self.get_state(), reward, done
        
    def render(self):
        # Draw background
        self.screen.fill(GRASS_COLOR)
        
        # Draw road
        pygame.draw.rect(self.screen, ROAD_COLOR, 
                        (ROAD_MARGIN, 0, LANE_WIDTH * 2, SCREEN_HEIGHT))
        
        # Draw lane markers
        for y in range(0, SCREEN_HEIGHT, 40):
            pygame.draw.rect(self.screen, WHITE,
                           (ROAD_MARGIN + LANE_WIDTH - 2, y, 4, 20))
            
        # Draw cars
        self.screen.blit(self.ego_car_img, (self.ego_x, self.ego_y))
        self.screen.blit(self.front_car_img, (self.front_car_x, self.front_car_y))
        
        # Draw speed indicators
        ego_speed_text = self.font.render(f"Ego Speed: {self.ego_speed:.1f}", True, WHITE)
        front_speed_text = self.font.render(f"Front Speed: {self.front_car_speed:.1f}", True, WHITE)
        self.screen.blit(ego_speed_text, (10, 10))
        self.screen.blit(front_speed_text, (10, 50))
        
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
    env = VariableSpeedEnvironment()
    state_size = 8  # Updated state size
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
            agent.save_model('variable_speed_model_best.pth')
            
        # Save checkpoint every 100 episodes
        if (episode + 1) % 100 == 0:
            agent.save_model(f'variable_speed_model_checkpoint_{episode+1}.pth')

if __name__ == "__main__":
    train()
