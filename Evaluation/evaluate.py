"""Evaluate either saved model on held-out MuJoCo crowd scenarios."""
import argparse
import sys
from pathlib import Path

root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root))
from Shared.sarl_agent import SARLPlanner, Training
from Shared.mujoco_crowd_env import run_episode

parser = argparse.ArgumentParser()
parser.add_argument('--model', choices=['ORCA-SARL', 'APF-SARL'], default='ORCA-SARL')
parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
parser.add_argument('--episodes', type=int, default=20)
args = parser.parse_args()
if args.episodes < 1:
    parser.error('--episodes must be positive')
folder = root / 'Model-Pretrained' / args.model
planner = SARLPlanner(str(folder / 'best.pt'), config=Training.load(folder / 'config.json'))
planner.net.to(args.device).eval()
results = [run_episode(num_humans=10, seed=i, sensor_noise=.03, planner_mode='sarl', sarl_planner=planner)
           for i in range(args.episodes)]
for key in ('success', 'collision', 'timeout', 'discomfort_rate'):
    print(f'{key}: {sum(float(row[key]) for row in results)/len(results):.1%}')
