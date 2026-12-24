"""Local web app + API used by the UI and the browser extension.

Runs on 127.0.0.1 only. Jobs run one at a time on a worker thread (stem separation is CPU/GPU heavy).
"""
from __future__ import annotations

import json
import logging
import queue
import shutil
import tempfile
import threading
import time
import traceback
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from pydantic import BaseModel

from . import __version__

log = logging.getLogger(__name__)
WEB = Path(__file__).parent / "web"
AUDIO_EXT = {".mp3", ".wav", ".flac", ".m4a", ".aac", ".ogg", ".opus", ".webm", ".aiff", ".aif", ".mp4", ".mov"}


@dataclass
class Job:
    id: str
    title: str
    source: str
    status: str = "queued"      # queued | downloading | running | done | error
    progress: float = 0.0
    message: str = "Waiting"
    result: Optional[str] = None  # library slug
    error: Optional[str] = None
    created: float = field(default_factory=time.time)
    path: Optional[Path] = None
    url: Optional[str] = None
    options: dict = field(default_factory=dict)

    def public(self):
        return {k: getattr(self, k) for k in ("id", "title", "source", "status", "progress", "message",
                                               "result", "error", "created")}


class UrlJob(BaseModel):
    url: str
    title: Optional[str] = None
    stems: bool = True
    piano: str = "auto"
    tempo_hint: Optional[float] = None


def capabilities() -> dict:
    from .separate import demucs_available
    from .transcribe import basic_pitch_available
    try:
        import yt_dlp  # noqa: F401
        ytdlp = True
    except Exception:
        ytdlp = False
    dev = "cpu"
    try:
        import torch
        dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    except Exception:
        pass
    from . import piano as _piano
    return {"version": __version__, "demucs": demucs_available(), "basic_pitch": basic_pitch_available(),
            "piano": _piano.available(),
            "url_import": ytdlp, "ffmpeg": shutil.which("ffmpeg") is not None, "device": dev}


def create_app(library: Path) -> FastAPI:
    library = Path(library).expanduser()
    library.mkdir(parents=True, exist_ok=True)
    app = FastAPI(title="Teardown", version=__version__)
    jobs: Dict[str, Job] = {}
    q: "queue.Queue[str]" = queue.Queue()
    caps = capabilities()

    # The extension calls from chrome-extension://<id>. Web pages are not allowed to drive the API.
    app.add_middleware(CORSMiddleware, allow_origin_regex=r"^(chrome-extension|moz-extension)://.*$",
                       allow_methods=["GET", "POST", "DELETE"], allow_headers=["Content-Type"])

    @app.middleware("http")
    async def origin_guard(request: Request, call_next):
        if request.method in ("POST", "DELETE"):
            origin = request.headers.get("origin", "")
            host = request.headers.get("host", "")
            ok = (not origin or origin.startswith(("chrome-extension://", "moz-extension://"))
                  or origin in (f"http://{host}", f"https://{host}"))
            if not ok:
                return JSONResponse({"detail": "origin not allowed"}, status_code=403)
        return await call_next(request)

    # ---------------- worker ----------------
    def worker():
        from .pipeline import run
        while True:
            jid = q.get()
            job = jobs.get(jid)
            if not job:
                continue
            tmp = Path(tempfile.mkdtemp(prefix="teardown_job_"))
            try:
                if job.url:
                    job.status, job.message = "downloading", "Downloading audio"
                    job.path, title = download(job.url, tmp, job)
                    if not job.options.get("title"):
                        job.title = title
                job.status = "running"

                def prog(f, m):
                    job.progress, job.message = float(f), m

                res = run(job.path, library, job.title, stems=job.options.get("stems", True),
                          piano_mode=job.options.get("piano", "auto"), tempo_hint=job.options.get("tempo_hint"),
                          progress=prog)
                job.result = Path(res["out_dir"]).name
                job.status, job.progress, job.message = "done", 1.0, "Done"
            except Exception as e:  # surface the real error to the UI
                log.error("job %s failed: %s", jid, traceback.format_exc())
                job.status, job.error, job.message = "error", f"{type(e).__name__}: {e}", "Failed"
            finally:
                shutil.rmtree(tmp, ignore_errors=True)
                if job.path and job.path.parent.name.startswith("teardown_upload_"):
                    shutil.rmtree(job.path.parent, ignore_errors=True)

    threading.Thread(target=worker, daemon=True).start()

    def enqueue(job: Job):
        jobs[job.id] = job
        q.put(job.id)
        return job.public()

    # ---------------- API ----------------
    @app.get("/api/health")
    def health():
        return {"ok": True, **caps, "library": str(library), "queued": q.qsize()}

    @app.post("/api/jobs")
    async def upload(file: UploadFile = File(...), title: Optional[str] = Form(None),
                     stems: bool = Form(True), piano: str = Form("auto"),
                     tempo_hint: Optional[float] = Form(None)):
        ext = Path(file.filename or "").suffix.lower()
        if ext not in AUDIO_EXT:
            raise HTTPException(400, f"Unsupported file type '{ext}'. Use mp3, wav, flac, m4a, ogg...")
        d = Path(tempfile.mkdtemp(prefix="teardown_upload_"))
        dst = d / f"upload{ext}"
        with open(dst, "wb") as f:
            shutil.copyfileobj(file.file, f)
        t = title or Path(file.filename).stem
        return enqueue(Job(id=uuid.uuid4().hex[:10], title=t, source=file.filename or "upload", path=dst,
                           options={"stems": stems, "title": title, "piano": piano,
                                    "tempo_hint": tempo_hint or None}))

    @app.post("/api/jobs/url")
    def from_url(body: UrlJob):
        if not caps["url_import"]:
            raise HTTPException(400, "URL import needs yt-dlp: pip install yt-dlp")
        if not body.url.startswith(("http://", "https://")):
            raise HTTPException(400, "Not a web URL")
        return enqueue(Job(id=uuid.uuid4().hex[:10], title=body.title or body.url, source=body.url,
                           url=body.url, options={"stems": body.stems, "title": body.title, "piano": body.piano,
                                                  "tempo_hint": body.tempo_hint}))

    @app.get("/api/jobs")
    def list_jobs():
        return sorted((j.public() for j in jobs.values()), key=lambda j: -j["created"])

    @app.get("/api/jobs/{jid}")
    def get_job(jid: str):
        if jid not in jobs:
            raise HTTPException(404, "no such job")
        return jobs[jid].public()

    @app.get("/api/library")
    def list_library():
        out = []
        for d in library.iterdir():
            f = d / "analysis.json"
            if d.is_dir() and f.exists():
                try:
                    a = json.loads(f.read_text())
                except Exception:
                    continue
                out.append({"slug": d.name, "title": a.get("title"), "key": a.get("key", {}).get("name"),
                            "camelot": a.get("key", {}).get("camelot"), "bpm": a.get("bpm"),
                            "time_signature": a.get("time_signature"), "duration": a.get("duration"),
                            "modified": f.stat().st_mtime})
        return sorted(out, key=lambda x: -x["modified"])

    def safe_dir(slug: str) -> Path:
        d = (library / slug).resolve()
        if library.resolve() not in d.parents or not (d / "analysis.json").exists():
            raise HTTPException(404, "not found")
        return d

    @app.get("/api/library/{slug}")
    def get_analysis(slug: str):
        d = safe_dir(slug)
        a = json.loads((d / "analysis.json").read_text())
        a["slug"] = slug
        a["song_map"] = (d / "Song Map.md").read_text() if (d / "Song Map.md").exists() else ""
        return a

    @app.delete("/api/library/{slug}")
    def delete_analysis(slug: str):
        d = safe_dir(slug)
        shutil.rmtree(d)
        z = library / f"{slug}.zip"
        z.unlink(missing_ok=True)
        return {"deleted": slug}

    @app.get("/files/{slug}/{path:path}")
    def get_file(slug: str, path: str):
        if path.endswith(".zip"):
            z = (library / path).resolve()
            if z.parent != library.resolve() or not z.exists():
                raise HTTPException(404, "not found")
            return FileResponse(z, filename=z.name)
        d = safe_dir(slug)
        f = (d / path).resolve()
        if d not in f.parents or not f.is_file():
            raise HTTPException(404, "not found")
        return FileResponse(f, filename=f.name)

    @app.get("/", response_class=HTMLResponse)
    def index():
        return (WEB / "index.html").read_text()

    return app


def download(url: str, dst: Path, job: Optional[Job] = None):
    """Fetch audio from a page URL with yt-dlp (YouTube, SoundCloud, Bandcamp, direct links...)."""
    import yt_dlp

    def hook(d):
        if job and d.get("status") == "downloading":
            tot = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
            if tot:
                job.progress = 0.02 * d.get("downloaded_bytes", 0) / tot
                job.message = f"Downloading audio ({d.get('downloaded_bytes', 0) * 100 // tot}%)"

    opts = {"format": "bestaudio/best", "outtmpl": str(dst / "dl.%(ext)s"), "noplaylist": True,
            "quiet": True, "no_warnings": True, "progress_hooks": [hook]}
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=True)
    files = [p for p in dst.iterdir() if p.name.startswith("dl.")]
    if not files:
        raise RuntimeError("download produced no audio file")
    title = info.get("title") or "song"
    artist = info.get("artist") or info.get("uploader")
    if artist and artist.lower() not in title.lower() and info.get("artist"):
        title = f"{artist} - {title}"
    return files[0], title
