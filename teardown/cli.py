"""Command line: `teardown analyze song.mp3` or `teardown serve`."""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import os

DEFAULT_LIBRARY = Path(os.environ.get("TEARDOWN_LIBRARY", Path.home() / "Music" / "Teardown"))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="teardown", description="Break a song into an Ableton rebuild kit.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("analyze", help="analyze an audio file")
    a.add_argument("input", type=Path)
    a.add_argument("-o", "--out", type=Path, default=DEFAULT_LIBRARY)
    a.add_argument("--title")
    a.add_argument("--no-stems", action="store_true", help="skip Demucs (much faster, less detail)")
    a.add_argument("--model", default="htdemucs_6s", help="Demucs model (htdemucs_6s, htdemucs, htdemucs_ft)")
    a.add_argument("--grid", type=float, default=0.25, help="quantize step in beats (0.25 = 16ths)")
    a.add_argument("--no-tags", action="store_true", help="skip instrument naming")
    a.add_argument("--piano", choices=["auto", "on", "off"], default="auto",
                   help="piano transcription: on = this is a piano recording; auto detects it")
    a.add_argument("--tempo-hint", type=float, help="rough tempo in BPM if the detected one is half/double")
    a.add_argument("--naming", choices=["auto", "edm", "song"], default="auto",
                   help="section names: edm (Intro/Build/Drop/Breakdown) or song (Verse/Chorus); auto picks")

    s = sub.add_parser("serve", help="run the web UI + extension endpoint")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8765")))
    s.add_argument("--library", type=Path, default=DEFAULT_LIBRARY)
    s.add_argument("--no-open", action="store_true", help="don't open the browser")

    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    if args.cmd == "analyze":
        from .pipeline import run
        res = run(args.input, args.out, args.title, stems=not args.no_stems, tags=not args.no_tags, naming=args.naming, piano_mode=args.piano, tempo_hint=args.tempo_hint,
                  model=args.model, quantize_step=args.grid)
        print(f"\n{res['title']}: {res['key']['name']} ({res['key']['camelot']}), {res['bpm']} BPM, "
              f"{res['time_signature']}")
        for ins in res["instruments"]:
            if ins["present"] and ins.get("names"):
                print(f"  {ins['label']:<24} {', '.join(n['name'] for n in ins['names'])}")
        for sec in res["sections"]:
            print(f"  bar {sec['ableton_bar']:>3}  {sec['name']:<12} {' | '.join(sec['progression'][:4])}")
        print(f"\nBundle: {res['out_dir']}  ({res['elapsed_s']} s)")
        return 0

    if args.cmd == "serve":
        import uvicorn
        from .server import create_app
        app = create_app(args.library)
        url = f"http://{'127.0.0.1' if args.host in ('0.0.0.0', '::') else args.host}:{args.port}"
        print(f"Teardown running at {url}  (library: {args.library})")
        if not args.no_open:
            import threading
            import webbrowser
            threading.Timer(1.2, lambda: webbrowser.open(url)).start()
        uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
        return 0


if __name__ == "__main__":
    sys.exit(main())
