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
LANE_WIDTH = 100
CAR_WIDTH = 70
CAR_HEIGHT = 120
ROAD_MARGIN = (SIM_WIDTH - (LANE_WIDTH * 2)) // 2  


WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
RED = (255, 0, 0)
GREEN = (0, 255, 0)
BLUE = (0, 0, 255)
GRAY = (128, 128, 128)
YELLOW = (255, 255, 0)
ROAD_COLOR = (50, 50, 50)
GRASS_COLOR = (34, 139, 34)


class DQN(nn.Module):
    def __init__(self, input_size, output_size):
        super(DQN, self).__init__()
       
        self.fc1 = nn.Linear(input_size, 256)
        self.dropout1 = nn.Dropout(0.2)
        self.fc2 = nn.Linear(256, 128)
        self.dropout2 = nn.Dropout(0.2)
        self.fc3 = nn.Linear(128, 64)
        self.fc4 = nn.Linear(64, output_size)
        
        
        self.ln1 = nn.LayerNorm(256)
        self.ln2 = nn.LayerNorm(128)
        self.ln3 = nn.LayerNorm(64)
        
    def forward(self, x):
        x = self.fc1(x)
        x = self.ln1(x)
        x = torch.relu(x)
        x = self.dropout1(x)
        
        x = self.fc2(x)
        x = self.ln2(x)
        x = torch.relu(x)
        x = self.dropout2(x)
        
        x = self.fc3(x)
        x = self.ln3(x)
        x = torch.relu(x)
        
        return self.fc4(x)

class Environment:
    def __init__(self):
        self.screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
        pygame.display.set_caption("Enhanced Overtaking DQN Simulation")
        
        
        self.reset()
        
        
        self.ego_car_img = pygame.Surface((CAR_WIDTH, CAR_HEIGHT))
        self.ego_car_img.fill(BLUE)
        self.front_car_img = pygame.Surface((CAR_WIDTH, CAR_HEIGHT))
        self.front_car_img.fill(RED)
        self.other_car_img = pygame.Surface((CAR_WIDTH, CAR_HEIGHT))
        self.other_car_img.fill(YELLOW)
        
        
        for car in [self.ego_car_img, self.front_car_img, self.other_car_img]:
            pygame.draw.rect(car, BLACK, (0, 0, CAR_WIDTH, CAR_HEIGHT), 2)
            pygame.draw.rect(car, BLACK, (10, 20, CAR_WIDTH-20, 30))  # Windows
            pygame.draw.rect(car, BLACK, (10, CAR_HEIGHT-40, CAR_WIDTH-20, 20))  # Rear window
        
        
        self.font = pygame.font.Font(None, 36)
        
    def reset(self):
        
        self.ego_x = ROAD_MARGIN + LANE_WIDTH/2 - CAR_WIDTH/2
        self.ego_y = SCREEN_HEIGHT - 150
        self.front_car_x = ROAD_MARGIN + LANE_WIDTH/2 - CAR_WIDTH/2
        self.front_car_y = SCREEN_HEIGHT - 400
        self.other_car_x = ROAD_MARGIN + LANE_WIDTH*1.5 - CAR_WIDTH/2
        self.other_car_y = SCREEN_HEIGHT - 600
        
        self.ego_speed = 4  
        self.front_car_speed = 3  
        self.other_car_speed = 2  
        self.ego_lane = 0  

        self.overtake_started = False
        self.overtake_completed = False
        
        return self.get_state()
        
    def get_state(self):
        # State: [ego_x, ego_y, front_car_x, front_car_y, other_car_x, other_car_y, ego_speed, ego_lane]
        return np.array([
            self.ego_x, self.ego_y, 
            self.front_car_x, self.front_car_y,
            self.other_car_x, self.other_car_y,
            self.ego_speed, self.ego_lane
        ])
    
    def check_collision(self):
        
        if (abs(self.ego_x - self.front_car_x) < CAR_WIDTH and 
            abs(self.ego_y - self.front_car_y) < CAR_HEIGHT * 0.8):
            return True
            
      
        if (abs(self.ego_x - self.other_car_x) < CAR_WIDTH and 
            abs(self.ego_y - self.other_car_y) < CAR_HEIGHT * 0.8):
            return True
            
        return False
    
    def step(self, action):
        
        reward = 0
        done = False
        

        if action == 1 and self.ego_lane == 1:  
            self.ego_x = ROAD_MARGIN + LANE_WIDTH/2 - CAR_WIDTH/2
            self.ego_lane = 0
        elif action == 2 and self.ego_lane == 0:  
            self.ego_x = ROAD_MARGIN + LANE_WIDTH*1.5 - CAR_WIDTH/2
            self.ego_lane = 1
        elif action == 3:  
            self.ego_speed = min(8, self.ego_speed + 1)
        elif action == 4:  
            self.ego_speed = max(2, self.ego_speed - 1)
            
        
        self.ego_y -= self.ego_speed
        self.front_car_y -= self.front_car_speed
        self.other_car_y -= self.other_car_speed
        
        if self.front_car_y < -CAR_HEIGHT:
            self.front_car_y = SCREEN_HEIGHT
        if self.other_car_y < -CAR_HEIGHT:
            self.other_car_y = SCREEN_HEIGHT
            
        
        if self.check_collision():
            reward = -100
            done = True
            
        
        distance_to_front = abs(self.front_car_y - self.ego_y)
        distance_to_other = abs(self.other_car_y - self.ego_y)
        
        
        reward += 0.1
        
        
        optimal_speed = self.front_car_speed + 1.5
        speed_diff = abs(self.ego_speed - optimal_speed)
        reward += max(0, 1 - speed_diff * 0.2)  

        safe_distance = CAR_HEIGHT * 1.5
        if distance_to_front < safe_distance and self.ego_lane == 0:
            reward -= 2.0  
        if distance_to_other < safe_distance and self.ego_lane == 1:
            reward -= 2.0  
        
        
        if self.ego_y < self.front_car_y and not self.overtake_started:
            self.overtake_started = True
            if self.ego_lane == 1:
                reward += 5  
        
        if self.ego_y < self.front_car_y - CAR_HEIGHT and not self.overtake_completed:
            self.overtake_completed = True
            if self.ego_lane == 1:
                reward += 15  
            else:
                reward += 5   
        
        
        if action in [1, 2]:
            if not (self.front_car_y - CAR_HEIGHT < self.ego_y < self.front_car_y + CAR_HEIGHT):
                reward -= 0.5  

        if self.check_collision():
            reward -= 20
            return self.get_state(), reward, True  
        
        if self.ego_y < 0:
            done = True
            if self.ego_y < self.front_car_y: 
                reward += 100
            else:
                reward -= 50
                
        return self.get_state(), reward, done
        
    def render(self, episode=0, total_episodes=0, reward=0, avg_reward=0, epsilon=0):
        
        self.screen.fill(GRASS_COLOR)
        
        
        pygame.draw.rect(self.screen, ROAD_COLOR, 
                        (ROAD_MARGIN, 0, LANE_WIDTH * 2, SCREEN_HEIGHT))
        
        
        for y in range(0, SCREEN_HEIGHT, 40):
            pygame.draw.rect(self.screen, WHITE,
                           (ROAD_MARGIN + LANE_WIDTH - 2, y, 4, 20))
            
        
        self.screen.blit(self.ego_car_img, (self.ego_x, self.ego_y))
        self.screen.blit(self.front_car_img, (self.front_car_x, self.front_car_y))
        self.screen.blit(self.other_car_img, (self.other_car_x, self.other_car_y))
        
        
        info_panel_rect = pygame.Rect(SIM_WIDTH, 0, INFO_PANEL_WIDTH, SCREEN_HEIGHT)
        pygame.draw.rect(self.screen, BLACK, info_panel_rect)
        pygame.draw.line(self.screen, WHITE, (SIM_WIDTH, 0), (SIM_WIDTH, SCREEN_HEIGHT), 2)
        
        
        y_offset = 20
        line_height = 30
        info_x = SIM_WIDTH + 10
        
        info_texts = [
            f"Episode: {episode}/{total_episodes}",
            f"Current Reward: {reward:.1f}",
            f"Avg Reward: {avg_reward:.1f}",
            f"Epsilon: {epsilon:.3f}",
            f"Ego Speed: {self.ego_speed:.1f}",
            f"Front Car Speed: {self.front_car_speed}",
            f"Lane: {'Right' if self.ego_lane == 1 else 'Left'}"
        ]
        
        for text in info_texts:
            text_surface = self.font.render(text, True, WHITE)
            self.screen.blit(text_surface, (info_x, y_offset))
            y_offset += line_height
        
        pygame.display.flip()
        
        # Draw information panel content
        y_offset = 20
        line_height = 30
        
        # Vehicle Information
        # title = self.font.render("Vehicle Information", True, WHITE)
        # self.screen.blit(title, (SIM_WIDTH + 10, y_offset))
        # y_offset += line_height * 1.5
        
        # Ego Car Info
        # info_texts = [
        #     f"Ego Car Speed: {self.ego_speed:.1f}",
        #     f"Ego Car Lane: {'Right' if self.ego_lane else 'Left'}",
        #     f"Ego Car Y-Pos: {int(self.ego_y)}",
        #     "",  # Spacing
        #     f"Front Car Speed: {self.front_car_speed:.1f}",
        #     f"Front Car Y-Pos: {int(self.front_car_y)}",
        #     "",  # Spacing
        #     f"Other Car Speed: {self.other_car_speed:.1f}",
        #     f"Other Car Y-Pos: {int(self.other_car_y)}",
        #     "",  # Spacing
        #     "Distance Info:",
        #     f"To Front Car: {abs(self.front_car_y - self.ego_y):.1f}",
        #     f"To Other Car: {abs(self.other_car_y - self.ego_y):.1f}"
        # ]
        
        # for text in info_texts:
        #     info_surface = self.font.render(text, True, WHITE)
        #     self.screen.blit(info_surface, (SIM_WIDTH + 20, y_offset))
        #     y_offset += line_height
        
        # Update display
        pygame.display.flip()

class DQNAgent:
    def __init__(self, state_size, action_size):
        self.state_size = state_size
        self.action_size = action_size
        self.memory = deque(maxlen=50000)  # Increased replay buffer
        self.gamma = 0.99  # Back to higher gamma for better long-term planning
        self.epsilon = 1.0
        self.epsilon_min = 0.05  # Keep some exploration
        self.epsilon_decay = 0.997  # Slower decay
        self.learning_rate = 0.0005  # More stable learning rate
        self.target_update_freq = 10  # Less frequent updates for stability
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
            
        # Convert memory to numpy arrays first
        minibatch = random.sample(self.memory, batch_size)
        states = np.array([t[0] for t in minibatch])
        actions = np.array([t[1] for t in minibatch])
        rewards = np.array([t[2] for t in minibatch])
        next_states = np.array([t[3] for t in minibatch])
        dones = np.array([t[4] for t in minibatch])
        
        # Convert to tensors
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.LongTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.FloatTensor(dones).to(self.device)
        
        # Get current Q values
        current_q_values = self.model(states).gather(1, actions.unsqueeze(1))
        
        # Get next Q values with target network
        with torch.no_grad():
            next_q_values = self.target_model(next_states).max(1)[0]
        
        # Compute target Q values
        target_q_values = rewards + (1 - dones) * self.gamma * next_q_values
        
        # Compute loss and update
        loss = nn.MSELoss()(current_q_values, target_q_values.unsqueeze(1))
        
        # Clip gradients to prevent exploding gradients
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        return loss.item()
        
    def update_target_model(self):
        self.target_model.load_state_dict(self.model.state_dict())

def train_dqn():
    env = Environment()
    state_size = 8
    action_size = 5
    agent = DQNAgent(state_size, action_size)
    batch_size = 64  # Smaller batch size for more frequent updates
    episodes = 2000
    
    # Training parameters
    best_reward = -float('inf')
    reward_window = deque(maxlen=50)  # Track last 50 episodes
    early_stop_threshold = 200  # Adjusted threshold
    min_episodes = 200  # Minimum episodes before early stopping
    
    # Initialize display
    pygame.display.set_caption("Overtaking DQN Training")
    clock = pygame.time.Clock()
    
    try:
        for episode in range(episodes):
            state = env.reset()
            total_reward = 0
            steps = 0
            done = False
            
            while not done:
                action = agent.act(state)
                next_state, reward, done = env.step(action)
                agent.remember(state, action, reward, next_state, done)
                state = next_state
                total_reward += reward
                steps += 1
                
                if len(agent.memory) > batch_size:
                    agent.replay(batch_size)
                
                # Render with training information
                env.render(
                    episode=episode+1,
                    total_episodes=episodes,
                    reward=total_reward,
                    avg_reward=sum(reward_window)/len(reward_window) if reward_window else 0,
                    epsilon=agent.epsilon
                )
                clock.tick(30)  # Limit to 30 FPS
                
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        pygame.quit()
                        return
            
            # Update target network periodically
            if episode % agent.target_update_freq == 0:
                agent.update_target_model()
                print(f"Target network updated at episode {episode+1}")
            
            # Decay epsilon
            if agent.epsilon > agent.epsilon_min:
                agent.epsilon *= agent.epsilon_decay
            
            # Track rewards
            reward_window.append(total_reward)
            avg_reward = sum(reward_window) / len(reward_window)
            
            # Save best model
            if avg_reward > best_reward:
                best_reward = avg_reward
                torch.save({
                    'model_state_dict': agent.model.state_dict(),
                    'optimizer_state_dict': agent.optimizer.state_dict(),
                    'episode': episode,
                    'reward': best_reward
                }, 'best_overtaking_model.pth')
            
            # Print progress every episode
            print(f"Episode: {episode+1}/{episodes}, Steps: {steps}")
            print(f"Total Reward: {total_reward:.2f}, Avg Reward: {avg_reward:.2f}")
            print(f"Epsilon: {agent.epsilon:.3f}, Best Reward: {best_reward:.2f}")
            
            # Save best model more frequently
            if total_reward > best_reward:
                best_reward = total_reward
                torch.save({
                    'model_state_dict': agent.model.state_dict(),
                    'optimizer_state_dict': agent.optimizer.state_dict(),
                    'episode': episode,
                    'reward': best_reward
                }, 'best_overtaking_model.pth')
            
            # Early stopping check
            if len(reward_window) == reward_window.maxlen and avg_reward > early_stop_threshold:
                print(f"\nEarly stopping at episode {episode+1} - Reached target performance!")
                break
                
    except KeyboardInterrupt:
        print("\nTraining interrupted by user")
    
    print("\nTraining completed!")
    print(f"Best average reward: {best_reward:.2f}")
    
    # Load the best model for final evaluation
    checkpoint = torch.load('best_overtaking_model.pth')
    agent.model.load_state_dict(checkpoint['model_state_dict'])
    return agent

if __name__ == "__main__":
    train_dqn()
