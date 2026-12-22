"""Record a gameplay GIF of a trained DQN agent.

Plays one episode with rendering turned on and saves the frames as a GIF.
"""

import argparse
import os
import sys

# Render without opening a window
os.environ.setdefault('SDL_VIDEODRIVER', 'dummy')

# Add parent directory to path to import config
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pygame
from PIL import Image

import config
from agents.dqn import DQNAgent
from environments.paper_io_env import PaperIOEnv

def record_gif(checkpoint_path: str, output_path: str, seed: int, max_steps: int = 2000,
               frame_skip: int = 6, size: int = 400):
    """Run the agent for one episode and save it as a GIF.

    Args:
        checkpoint_path: Path to DQN checkpoint
        output_path: Where to save the GIF
        seed: Seed for the episode (controls opponent spawns)
        max_steps: Max number of steps to record
        frame_skip: Only keep every Nth frame to keep the file small
        size: Width and height of the GIF in pixels
    """
    env = PaperIOEnv(
        grid_size=config.ENV_CONFIG['grid_size'],
        num_opponents=config.ENV_CONFIG['num_opponents'],
        max_steps=config.ENV_CONFIG['max_steps'],
        render_mode='human'
    )
    agent = DQNAgent(20, 3)
    agent.load(checkpoint_path)

    state, _ = env.reset(seed=seed)
    frames = []

    for step in range(max_steps):
        action = agent.select_action(state, training=False)
        state, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        if step % frame_skip == 0 or done:
            env.render()
            # pygame arrays are (width, height), PIL wants (height, width)
            pixels = pygame.surfarray.array3d(env.renderer.screen).swapaxes(0, 1)
            frames.append(Image.fromarray(pixels).resize((size, size), Image.NEAREST))

        if done:
            break

    env.close()

    frames[0].save(output_path, save_all=True, append_images=frames[1:],
                   duration=60, loop=0, optimize=True)
    print(f"Saved {len(frames)} frames to {output_path} (final score: {info['score']:.1%})")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Record a gameplay GIF of the DQN agent')
    parser.add_argument('--checkpoint', type=str, default=config.EVAL_CONFIG['checkpoint_path'])
    parser.add_argument('--output', type=str, default=os.path.join(config.PATHS['results_dir'], 'gameplay.gif'))
    parser.add_argument('--seed', type=int, default=config.RANDOM_SEED + config.EVAL_CONFIG['seed_offset'])
    args = parser.parse_args()

    record_gif(args.checkpoint, args.output, args.seed)
