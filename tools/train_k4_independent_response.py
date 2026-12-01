"""Resume the deployed K4 service through the current training entry point."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from diffusion_policy.training.pipeline import main

if __name__ == '__main__':
    stage = 'renderer' if sys.argv[1:] == ['renderer'] else 'all'
    main([stage, '--task', 'k4'])
