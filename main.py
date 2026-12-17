#!/usr/bin/env python3
"""JAKA Robot Agent. Run from a checkout with python main.py --help."""
import argparse
import sys
from importlib import import_module
from pathlib import Path


def main():
    # One checkout bootstrap for all services, including child processes on Windows.
    sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
    from jaka_robot.cli import COMMANDS

    parser = argparse.ArgumentParser(
        description="JAKA Robot Agent",
        usage="%(prog)s <command> [options]",
        epilog="\n".join(f"  {name:16}  {desc}" for name, (_, desc) in COMMANDS.items()),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("command", choices=COMMANDS, metavar="command", help="选择下面一个入口")
    # Pass through everything after the command, including --help and positional arguments.
    command = parser.parse_args(sys.argv[1:2]).command
    sys.argv[:2] = [f"{parser.prog} {command}"]
    module, _ = COMMANDS[command]
    return import_module("jaka_robot." + module).main()


if __name__ == "__main__":
    raise SystemExit(main())
