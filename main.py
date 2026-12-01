import argparse
import json
import subprocess
import sys
from pathlib import Path


# Startar Cpp programmet.
# Orkestratorn (edge) skickar körläget som flagga. Cpp behöver inte läget, så vi skickar bara
# json-filerna vidare och skriver läget i resultatet efteråt (edge kontrollerar att det stämmer).

MODES = {
    "--production": "production",
    "--test": "test",
    "--data-aquisition": "acquisition",
    "--data-acquisition": "acquisition",
    "--demo": "demo",
}

folder = Path(__file__).resolve().parent
binary = folder / "build/gd_classifier"

parser = argparse.ArgumentParser(description="Kör en video genom YOLO, spårningen och ViT.")
for flag, mode in MODES.items():
    parser.add_argument(flag, dest="mode", action="store_const", const=mode)
parser.add_argument("--request", required=True, help="json från orkestratorn")
parser.add_argument("--output", required=True, help="här sparas resultatet")
parser.add_argument("--config", default=str(folder / "configs/video.yaml"))
parser.add_argument("--models-dir")
parser.add_argument("--record-id")  # skickas av edge men används inte
parser.add_argument("--managed-retention", action="store_true")  # skickas av edge men används inte
parser.set_defaults(mode="production")
arguments = parser.parse_args()

if not binary.is_file():
    raise SystemExit("bygg cpp först")

command = [str(binary), "--request", arguments.request, "--output", arguments.output, "--config", arguments.config]
if arguments.models_dir:
    command += ["--models-dir", arguments.models_dir]

finished = subprocess.run(command)
if finished.returncode != 0:
    sys.exit(finished.returncode)

output = Path(arguments.output)
result = json.loads(output.read_text())
result["mode"] = arguments.mode
output.write_text(json.dumps(result) + "\n")
