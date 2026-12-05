"""Command line: analyze a video, run the synthetic demo, or serve the page."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from swingcoach import __version__
from swingcoach.env import load_dotenv
from swingcoach.errors import SwingCoachError
from swingcoach.pipeline import analyze_demo, analyze_video, write_outputs
from swingcoach.report import one_line, render_markdown


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except SwingCoachError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="swingcoach",
        description="Measure a baseball swing from a phone video and, if you ask, have Grok write three cues.",
    )
    parser.add_argument("--version", action="version", version=f"swingcoach {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    analyze = sub.add_parser("analyze", help="Read a video you have permission to use.")
    analyze.add_argument("video", type=Path)
    analyze.add_argument("--handedness", choices=("right", "left"), default="right")
    analyze.add_argument("--view", choices=("side", "front"), default="side")
    analyze.add_argument("--output", type=Path, default=Path("swingcoach-out"))
    analyze.add_argument(
        "--no-report",
        action="store_true",
        help="Skip Grok and write local notes from the measurements.",
    )
    analyze.set_defaults(func=cmd_analyze)

    demo = sub.add_parser("demo", help="Run the built-in diagram swing. No real footage.")
    demo.add_argument("--pattern", choices=("steady", "lunging"), default="steady")
    demo.add_argument("--handedness", choices=("right", "left"), default="right")
    demo.add_argument("--output", type=Path, default=Path("swingcoach-out"))
    demo.add_argument(
        "--grok",
        action="store_true",
        help="Send the synthetic stills and numbers to Grok. Needs XAI_API_KEY.",
    )
    demo.set_defaults(func=cmd_demo)

    serve = sub.add_parser("serve", help="Open the local page.")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.set_defaults(func=cmd_serve)
    return parser


def cmd_analyze(args: argparse.Namespace) -> int:
    analysis = analyze_video(
        args.video,
        handedness=args.handedness,
        view=args.view,
        want_grok=not args.no_report,
    )
    return _save_and_print(analysis, args.output)


def cmd_demo(args: argparse.Namespace) -> int:
    analysis = analyze_demo(
        args.pattern,
        handedness=args.handedness,
        want_grok=args.grok,
    )
    return _save_and_print(analysis, args.output)


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    print(f"Swing Coach at http://{args.host}:{args.port}")
    uvicorn.run("swingcoach.app:app", host=args.host, port=args.port, reload=False)
    return 0


def _save_and_print(analysis, output: Path) -> int:
    write_outputs(analysis, output)
    print(render_markdown(analysis))
    print(one_line(analysis.metrics))
    print(f"\nSaved to {output.resolve()}")
    if analysis.report.error:
        print(f"Grok report failed: {analysis.report.error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
