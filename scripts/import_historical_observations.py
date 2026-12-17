#!/usr/bin/env python3
"""Verify and register original RGB-D observations; never upload or change maps."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from jaka_robot.scene_graph.history import import_batch


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--graph',type=Path,required=True)
    parser.add_argument('--media-root',type=Path,required=True)
    args=parser.parse_args()
    result=import_batch(args.source,args.graph,args.media_root)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
