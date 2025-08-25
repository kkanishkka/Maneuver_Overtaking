import pygame
import numpy as np
from collections import deque
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg

class PerformanceMetrics:
    def __init__(self, history_size=100):
        self.rewards_history = deque(maxlen=history_size)
        self.speed_history = deque(maxlen=history_size)
        self.success_history = deque(maxlen=history_size)
        self.collision_count = 0
        self.episode_count = 0
        self.current_reward = 0
        
    def update(self, reward, speed, success):
        self.rewards_history.append(reward)
        self.speed_history.append(speed)
        self.success_history.append(1 if success else 0)
        self.current_reward = reward
        
    def increment_collision(self):
        self.collision_count += 1
        
    def increment_episode(self):
        self.episode_count += 1
        
    def get_success_rate(self):
        if not self.success_history:
            return 0
        return sum(self.success_history) / len(self.success_history)

class PerformanceDisplay:
    def __init__(self, screen_width, screen_height):
        self.screen_width = screen_width
        self.screen_height = screen_height
        self.graph_width = 250
        self.graph_height = 150
        self.metrics_height = 200
        self.metrics_width = 250
        self.font = pygame.font.Font(None, 32)
        self.right_panel_width = 270  # Width of the entire right panel
        
    def create_graph_surface(self, data, title, color):
        fig, ax = plt.subplots(figsize=(self.graph_width/100, self.graph_height/100), dpi=100)
        ax.plot(data, color=color)
        ax.set_title(title)
        ax.grid(True)
        
        canvas = FigureCanvasAgg(fig)
        canvas.draw()
        renderer = canvas.get_renderer()
        raw_data = renderer.tostring_rgb()
        plt.close(fig)
        
        surface = pygame.image.fromstring(raw_data, (self.graph_width, self.graph_height), "RGB")
        return surface
    
    def draw_metrics(self, screen, metrics, ego_speed=0, other_speed=0):
        # Right panel background
        x = self.screen_width - self.right_panel_width - 10
        panel_height = self.screen_height - 20
        pygame.draw.rect(screen, (200, 200, 200), 
                        (x, 10, self.right_panel_width, panel_height))
        
        # Metrics text
        texts = [
            f"Episode: {metrics.episode_count}",
            f"Collisions: {metrics.collision_count}",
            f"Current Reward: {metrics.current_reward:.2f}",
            f"Success Rate: {metrics.get_success_rate():.2%}",
            "",  # Spacing
            f"Ego Speed: {ego_speed:.1f}",
            f"Other Speed: {other_speed:.1f}"
        ]
        
        for i, text in enumerate(texts):
            surface = self.font.render(text, True, (0, 0, 0))
            screen.blit(surface, (x + 10, 20 + i * 30))
    
    def draw_graphs(self, screen, metrics):
        if len(metrics.rewards_history) > 0:
            x = self.screen_width - self.right_panel_width - 10
            
            # Rewards graph
            rewards_graph = self.create_graph_surface(
                list(metrics.rewards_history), "Rewards History", "blue")
            screen.blit(rewards_graph, (x + 10, 250))
            
            # Speed graph
            speed_graph = self.create_graph_surface(
                list(metrics.speed_history), "Speed History", "green")
            screen.blit(speed_graph, (x + 10, 420))

def draw_road(screen, width, height, margin, lane_width):
    # Road background
    road_rect = pygame.Rect(margin, 0, lane_width * 2, height)
    pygame.draw.rect(screen, (50, 50, 50), road_rect)
    
    # Lane markers
    center_x = margin + lane_width
    marker_length = 30
    gap_length = 40
    total_length = marker_length + gap_length
    
    for y in range(0, height, total_length):
        pygame.draw.rect(screen, (255, 255, 255),
                        (center_x - 2, y, 4, marker_length))
    
    # Road edges
    pygame.draw.line(screen, (255, 255, 255), (margin, 0),
                    (margin, height), 2)
    pygame.draw.line(screen, (255, 255, 255), (margin + lane_width * 2, 0),
                    (margin + lane_width * 2, height), 2)

def create_car_sprite(width, height, color, details_color=(0, 0, 0)):
    surface = pygame.Surface((width, height))
    surface.fill(color)
    
    # Car body outline
    pygame.draw.rect(surface, details_color, (0, 0, width, height), 2)
    
    # Windows
    window_margin = width * 0.15
    window_width = width - 2 * window_margin
    
    # Front window
    pygame.draw.rect(surface, details_color,
                    (window_margin, height * 0.2,
                     window_width, height * 0.15))
    
    # Rear window
    pygame.draw.rect(surface, details_color,
                    (window_margin, height * 0.65,
                     window_width, height * 0.15))
    
    # Wheels
    wheel_width = width * 0.2
    wheel_height = height * 0.1
    
    # Front wheels
    pygame.draw.rect(surface, details_color,
                    (-2, height * 0.15, wheel_width, wheel_height))
    pygame.draw.rect(surface, details_color,
                    (width - wheel_width + 2, height * 0.15,
                     wheel_width, wheel_height))
    
    # Rear wheels
    pygame.draw.rect(surface, details_color,
                    (-2, height * 0.75, wheel_width, wheel_height))
    pygame.draw.rect(surface, details_color,
                    (width - wheel_width + 2, height * 0.75,
                     wheel_width, wheel_height))
    
    return surface
