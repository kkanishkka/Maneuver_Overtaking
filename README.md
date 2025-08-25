# DQN Overtaking Simulation

This project implements a Deep Q-Network (DQN) learning algorithm for an autonomous vehicle overtaking maneuver simulation using Pygame.

## Features
- Two-lane environment with moving vehicles
- Static obstacle placement
- DQN-based learning for optimal overtaking decisions
- Visual simulation using Pygame
- Realistic vehicle dynamics and collision detection

## Requirements
- Python 3.8+
- PyTorch
- Pygame
- NumPy
- Gymnasium

## Installation
1. Install the required packages:
```bash
pip install -r requirements.txt
```

2. Generate the vehicle images:
```bash
python create_images.py
```

3. Run the simulation:
```bash
python overtaking_dqn.py
```

## How it Works
- The ego vehicle (green) learns to overtake the front vehicle (blue) while avoiding the static obstacle (red)
- The DQN agent makes decisions based on:
  - Vehicle positions
  - Current lane
  - Relative speeds
  - Distance to obstacles
- Actions available to the agent:
  - Maintain current state
  - Change lane left/right
  - Speed up
  - Slow down
- Rewards:
  - Positive reward for successful overtaking
  - Negative reward for collisions
  - Small positive reward for maintaining safe distance
