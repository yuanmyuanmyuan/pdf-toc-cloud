from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from pdf_toc_cloud.frontend.cli import build_parser, ensure_utf8_runtime, run_cli


def main(argv: list[str] | None = None) -> None:
    ensure_utf8_runtime()
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.input:
        if not args.output:
            parser.error("CLI 模式下必须同时指定 --output / -o")
        sys.exit(run_cli(args))

    from pdf_toc_cloud.frontend.web_app import launch_web_ui

    sys.exit(
        launch_web_ui(
            browser_only=bool(args.browser),
            no_open=bool(args.no_open),
            port=int(args.port or 0),
        )
    )


if __name__ == "__main__":
    main()
