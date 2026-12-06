import argparse
import json

from .playground.profiles import HARDWARE


def main():
    parser = argparse.ArgumentParser(prog="roborouter")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("assets", help="Download and verify the robot meshes")
    web = commands.add_parser("playground", help="Launch the local MuJoCo UI")
    web.add_argument("--port", type=int, default=8765)
    run = commands.add_parser("run", help="Run the same scene from the terminal")
    run.add_argument("--mode", choices=["script", "poke", "dream-1", "dm05", "wall-oss-1.0"], default="script")
    run.add_argument("--hardware", choices=list(HARDWARE), default="ur5e")
    run.add_argument("--prompt", default="Place the banana on the plate.")
    run.add_argument("--turns", type=int, metavar="N", default=1, help="Number of turns to run (positive integer, default: 1)")
    run.add_argument("--layout", type=int, choices=range(1, 11), default=1)
    run.add_argument("--assets", nargs="*", help="Tabletop asset IDs, e.g. lemon can tray")
    commands.add_parser("models", help="List model IDs and hardware profiles")
    infer = commands.add_parser(
        "infer", help="Request one action chunk from a provider"
    )
    infer.add_argument("--model", required=True)
    infer.add_argument("--instruction", required=True)
    infer.add_argument(
        "--observation", required=True, help="Path to an observation JSON file"
    )
    args = parser.parse_args()
    if args.command == "run" and args.turns < 1:
        run.error("--turns must be a positive integer")
    if args.command == "models":
        from .contracts import MODELS

        for model, spec in MODELS.items():
            print(f"{model}  {spec.hardware}  {spec.env}")
        return
    if args.command == "infer":
        from dataclasses import asdict
        from pathlib import Path
        from .sdk import RoboRouter

        result = RoboRouter().infer(
            model=args.model,
            instruction=args.instruction,
            observation=json.loads(Path(args.observation).read_text()),
        )
        print(json.dumps(asdict(result), allow_nan=False))
        return
    from .playground.install_assets import main as install

    install()
    if args.command == "assets":
        return
    if args.command == "playground":
        from .playground.web import serve

        serve(args.port)
    else:
        from .playground.studio import Studio

        bench = Studio()
        try:
            bench.reset(args.hardware, args.layout - 1, args.assets)
            for _ in range(args.turns):
                bench.step("poke-aurora" if args.mode == "poke" else args.mode, args.prompt, max_turns=args.turns)
                print(
                    json.dumps(
                        {
                            "mode": args.mode,
                            "turn": bench.turn,
                            "placements": bench.placements,
                        }
                    )
                )
        finally:
            bench.close()


if __name__ == "__main__":
    main()
