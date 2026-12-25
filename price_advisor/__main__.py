"""Command line entry point: `python -m price_advisor demo|serve`."""

from __future__ import annotations

import argparse
import sys


def main() -> None:
    parser = argparse.ArgumentParser(prog="price_advisor", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("demo", help="run both workflows in the terminal on made-up listings")
    serve = commands.add_parser("serve", help="start the web app on made-up listings")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    if args.command == "demo":
        from price_advisor.demo.run import run_demo

        run_demo()
        return

    import uvicorn

    from price_advisor.app.api import build_app
    from price_advisor.demo.build import build_demo

    print("Building the made-up catalogue and training the demo model...", flush=True)
    uvicorn.run(build_app(build_demo()), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
