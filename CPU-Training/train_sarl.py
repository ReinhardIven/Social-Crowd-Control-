"""Run the original serial SARL training workflow on CPU."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from Shared.sarl_agent import train_sarl

if __name__ == "__main__":
    train_sarl(device="cpu")
