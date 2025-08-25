import pygame
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random
from collections import deque
import math


pygame.init()


SCREEN_WIDTH = 1024
SCREEN_HEIGHT = 768
INFO_PANEL_WIDTH = 300
SIM_WIDTH = SCREEN_WIDTH - INFO_PANEL_WIDTH
LANE_WIDTH = 80
CAR_WIDTH = 60
CAR_HEIGHT = 100


WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
RED = (255, 0, 0)
GREEN = (0, 255, 0)
BLUE = (0, 0, 255)
GRAY = (128, 128, 128)


class DQN(nn.Module):
    def __init__(self, input_size, output_size):
        super(DQN, self).__init__()
        self.fc1 = nn.Linear(input_size, 64)
        self.fc2 = nn.Linear(64, 32)
        self.fc3 = nn.Linear(32, output_size)
        
    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)

class Environment:
    def __init__(self):
        self.screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
        pygame.display.set_caption("Overtaking DQN Simulation")
        self.font = pygame.font.Font(None, 36)
        self.episode_count = 0
        self.current_reward = 0
        self.current_epsilon = 1.0
        
        
        self.left_lane_center = SIM_WIDTH//4 + LANE_WIDTH//2 - CAR_WIDTH//2
        self.right_lane_center = SIM_WIDTH//4 + LANE_WIDTH*1.5 - CAR_WIDTH//2
        
        
        self.ego_x = self.left_lane_center
        self.ego_y = SCREEN_HEIGHT - 150
        self.front_car_x = self.left_lane_center
        self.front_car_y = SCREEN_HEIGHT - 300
        self.obstacle_x = self.right_lane_center
        self.obstacle_y = SCREEN_HEIGHT // 2
        
        self.ego_speed = 5
        self.front_car_speed = 3  
        self.ego_lane = 0  
        self.min_safe_distance = CAR_HEIGHT * 1.5  

        self.ego_car_img = pygame.image.load("ego_car.png")
        self.ego_car_img = pygame.transform.scale(self.ego_car_img, (CAR_WIDTH, CAR_HEIGHT))
        self.front_car_img = pygame.image.load("front_car.png")
        self.front_car_img = pygame.transform.scale(self.front_car_img, (CAR_WIDTH, CAR_HEIGHT))
        self.obstacle_img = pygame.image.load("obstacle.png")
        self.obstacle_img = pygame.transform.scale(self.obstacle_img, (CAR_WIDTH, CAR_WIDTH))
        
    def get_state(self):
        
        return np.array([
            self.ego_x, self.ego_y, 
            self.front_car_x, self.front_car_y,
            self.obstacle_x, self.obstacle_y,
            self.ego_speed, self.ego_lane
        ])
    
    def step(self, action):
        
        reward = 0
        done = False
        
        if action == 1 and self.ego_lane == 1:  
            self.ego_x = self.left_lane_center
            self.ego_lane = 0
        elif action == 2 and self.ego_lane == 0:  
            self.ego_x = self.right_lane_center
            self.ego_lane = 1
        elif action == 3:  
            self.ego_speed = min(8, self.ego_speed + 1)
        elif action == 4:  
            self.ego_speed = max(2, self.ego_speed - 1)
            
        
        self.ego_y -= self.ego_speed
        self.front_car_y -= self.front_car_speed
        
    
        if self.check_collision():
            reward = -100
            done = True
        
    
        distance_to_front = abs(self.front_car_y - self.ego_y)
        if distance_to_front < self.min_safe_distance and self.ego_lane == 0:
            reward -= 10
        
      
        if self.ego_y < self.front_car_y - CAR_HEIGHT:
            if self.ego_lane == 1:  
                reward += 50
            else:
                reward += 20
        
        
        if action in [1, 2]:
            reward -= 2
        
        
        if self.ego_speed > self.front_car_speed:
            reward += 1
        
        if self.ego_y < 0 or self.front_car_y < 0:
            done = True
            if self.ego_y < self.front_car_y: 
                reward += 100
            else:
                reward -= 50
            reward = 100
            done = True
            
        
        if self.front_car_y - self.ego_y > CAR_HEIGHT * 1.5:
            reward += 1
            

        if self.ego_y < 0 or self.front_car_y < 0:
            self.reset()
            
        return self.get_state(), reward, done
    
    def check_collision(self):
        ego_rect = pygame.Rect(self.ego_x, self.ego_y, CAR_WIDTH, CAR_HEIGHT)
        front_car_rect = pygame.Rect(self.front_car_x, self.front_car_y, CAR_WIDTH, CAR_HEIGHT)
        obstacle_rect = pygame.Rect(self.obstacle_x, self.obstacle_y, CAR_WIDTH, CAR_WIDTH)
        
        return ego_rect.colliderect(front_car_rect) or ego_rect.colliderect(obstacle_rect)
    
    def reset(self):
        self.ego_x = self.left_lane_center
        self.ego_y = SCREEN_HEIGHT - 150
        self.front_car_x = self.left_lane_center
        self.front_car_y = SCREEN_HEIGHT - 300
        self.obstacle_x = self.right_lane_center
        self.obstacle_y = SCREEN_HEIGHT // 2
        self.ego_speed = 5
        self.ego_lane = 0
        return self.get_state()
    
    def render(self):
        self.screen.fill(WHITE)
        
       
        pygame.draw.rect(self.screen, GRAY, (SIM_WIDTH//4 - 10, 0, LANE_WIDTH*2 + 20, SCREEN_HEIGHT))
        pygame.draw.line(self.screen, WHITE, (SIM_WIDTH//4, 0), (SIM_WIDTH//4, SCREEN_HEIGHT), 2)
        pygame.draw.line(self.screen, WHITE, (SIM_WIDTH//4 + LANE_WIDTH, 0), 
                        (SIM_WIDTH//4 + LANE_WIDTH, SCREEN_HEIGHT), 2)
        
        
        self.screen.blit(self.ego_car_img, (self.ego_x, self.ego_y))
        self.screen.blit(self.front_car_img, (self.front_car_x, self.front_car_y))
        self.screen.blit(self.obstacle_img, (self.obstacle_x, self.obstacle_y))
        
        
        self.render_info_panel()
        
        pygame.display.flip()
        
    def render_info_panel(self):
        
        info_panel_rect = pygame.Rect(SIM_WIDTH, 0, INFO_PANEL_WIDTH, SCREEN_HEIGHT)
        pygame.draw.rect(self.screen, BLACK, info_panel_rect)
        pygame.draw.line(self.screen, WHITE, (SIM_WIDTH, 0), (SIM_WIDTH, SCREEN_HEIGHT), 2)
        
        
        y_offset = 20
        line_height = 30
        
        info_texts = [
            f"Episode: {self.episode_count}",
            f"Current Reward: {self.current_reward:.1f}",
            f"Epsilon: {self.current_epsilon:.3f}",
            f"Ego Speed: {self.ego_speed}",
            f"Current Lane: {'Right' if self.ego_lane else 'Left'}"
        ]
        
        for text in info_texts:
            text_surface = self.font.render(text, True, WHITE)
            self.screen.blit(text_surface, (SIM_WIDTH + 20, y_offset))
            y_offset += line_height

class DQNAgent:
    def __init__(self, state_size, action_size):
        self.state_size = state_size
        self.action_size = action_size
        self.memory = deque(maxlen=2000)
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
        if random.random() <= self.epsilon:
            return random.randrange(self.action_size)
        
        with torch.no_grad():
            state = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            act_values = self.model(state)
            return torch.argmax(act_values[0]).item()
        
    def replay(self, batch_size):
        if len(self.memory) < batch_size:
            return
            
        minibatch = random.sample(self.memory, batch_size)
        states = torch.FloatTensor([i[0] for i in minibatch]).to(self.device)
        actions = torch.LongTensor([i[1] for i in minibatch]).to(self.device)
        rewards = torch.FloatTensor([i[2] for i in minibatch]).to(self.device)
        next_states = torch.FloatTensor([i[3] for i in minibatch]).to(self.device)
        dones = torch.FloatTensor([i[4] for i in minibatch]).to(self.device)
        
        current_q_values = self.model(states).gather(1, actions.unsqueeze(1))
        next_q_values = self.target_model(next_states).max(1)[0].detach()
        target_q_values = rewards + (1 - dones) * self.gamma * next_q_values
        
        loss = nn.MSELoss()(current_q_values.squeeze(), target_q_values)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
            
    def update_target_model(self):
        self.target_model.load_state_dict(self.model.state_dict())

def train_dqn():
    env = Environment()
    state_size = 8  
    action_size = 5  
    agent = DQNAgent(state_size, action_size)
    batch_size = 32
    episodes = 1000
    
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
        
        
        env.episode_count = episode + 1
        env.current_reward = total_reward
        env.current_epsilon = agent.epsilon
        
        print(f"Episode: {episode + 1}/{episodes}, Total Reward: {total_reward}, Epsilon: {agent.epsilon:.2f}")

def main():
    env = Environment()
    state_size = 8
    action_size = 5
    agent = DQNAgent(state_size, action_size)
    batch_size = 32
    episodes = 1000

    
    for episode in range(episodes):
        state = env.reset()
        total_reward = 0
        done = False
        
        while not done:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    return
                    
            action = agent.act(state)
            next_state, reward, done = env.step(action)
            agent.remember(state, action, reward, next_state, done)
            state = next_state
            total_reward += reward
            
            env.render()
            pygame.time.delay(50)
            
            agent.replay(batch_size)
            
        if episode % 10 == 0:
            agent.update_target_model()
            print(f"Episode: {episode}, Total Reward: {total_reward}, Epsilon: {agent.epsilon:.2f}")

if __name__ == "__main__":
    train_dqn()
