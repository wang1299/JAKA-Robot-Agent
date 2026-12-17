"""Single-script SSH entry point for the BoxFusion task protocol."""
from pathlib import Path
import sys


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    from jaka_robot.scene_graph.boxfusion.queue import main

    raise SystemExit(main())
