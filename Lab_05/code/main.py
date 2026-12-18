"""Course-compatible launcher for Lab 5. Run inside the separate reproduction copy."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("config.yml"))
    parser.add_argument("--host", choices=("local", "server"), default="local")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    lab = Path(__file__).resolve().parents[1]
    config = lab/"code"/args.config if args.config == Path("config.yml") else args.config
    target = lab/"configs"/"experiment.json"
    if json.loads(config.read_text(encoding="utf8")) != json.loads(target.read_text(encoding="utf8")):
        parser.error("The course config and the experiment JSON must agree.")
    if args.check:
        print("Lab 5 config OK", args.host)
    else:
        subprocess.run([sys.executable, str(lab.parent/"OMG_retrain"/"deep.py"), "5"],
                       cwd=lab.parent, check=True)
