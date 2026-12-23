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
parser.add_argument('--view', action='store_true', help='Open the interactive MuJoCo viewer')
parser.add_argument('--episodes', type=int, help='Defaults to one with --view and 20 otherwise')
parser.add_argument('--seed', type=int, default=0, help='First scenario seed')
parser.add_argument('--humans', type=int, default=10, help='Pedestrians per episode')
args = parser.parse_args()
episodes = args.episodes if args.episodes is not None else (1 if args.view else 20)
if episodes < 1:
    parser.error('--episodes must be positive')
if args.seed < 0 or args.humans < 0:
    parser.error('--seed and --humans must be nonnegative')
folder = root / 'Model-Pretrained' / args.model
planner = SARLPlanner(str(folder / 'best.pt'), config=Training.load(folder / 'config.json'))
planner.net.to(args.device).eval()
results = [run_episode(num_humans=args.humans, seed=i, sensor_noise=.03,
                       planner_mode='sarl', sarl_planner=planner, view=args.view)
           for i in range(args.seed, args.seed + episodes)]
for key in ('success', 'collision', 'timeout', 'discomfort_rate'):
    print(f'{key}: {sum(float(row[key]) for row in results)/len(results):.1%}')
