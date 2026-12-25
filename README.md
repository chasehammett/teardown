# Teardown

Take a song apart so you can rebuild it yourself in Ableton Live.

Drop in a track (or send one from YouTube, SoundCloud or Bandcamp with the browser extension) and Teardown gives you:

- **Key** (with Camelot code and runner-up candidates), **tempo**, **time signature**
- **Chords** for every bar, with Roman numerals, slash chords and a chart that follows playback
- **Song form**: Intro / Verse / Chorus / Bridge / Outro with Ableton bar numbers
- **Instruments, named**: "Electric bass", "Acoustic guitar", "Electric piano", "Strings", "Female vocal"... per stem and per section, plus tone and range
- **Stems**: drums, bass, vocals, guitar, piano, other (Demucs `htdemucs_6s`), named after what's in them
- **MIDI, split the way you rebuild a song**:
  - **Melody (topline)**: the song's main line, the vocal where there is one and the instrumental lead elsewhere
  - **Lead Vocal** and one **Lead** per instrument stem (e.g. "Synth Lead") when that stem carries a line
  - **Chords** (detected, voice-led) and one **Harmony** part per instrument stem (the pads/comping with the lead taken out)
  - **Bass**, **Drums** (mapped to a Drum Rack) and a **Bass Guide** of chord roots
- **Piano songs**: a dedicated piano transcription model (with velocities and sustain pedal) for piano and keys
- **Main drum groove** as a 16-step grid

Everything is written as an **Ableton-ready kit**: the stems are padded so the first downbeat lands exactly on a bar line, and every MIDI file is on the same grid, so they line up the moment you drop them in.

![Teardown](docs/screenshot.png)

![Instruments](docs/instruments.png)

## Install

You need Python 3.10+ and ffmpeg.

```bash
git clone <this repo> teardown && cd teardown
./scripts/install.sh          # macOS / Linux
# Windows: powershell -ExecutionPolicy Bypass -File scripts\install.ps1
```

Then:

```bash
source .venv/bin/activate
teardown serve                # opens http://127.0.0.1:8765
```

The first analysis downloads the Demucs model (~80 MB). Apple Silicon uses the GPU (MPS) automatically, NVIDIA uses CUDA, otherwise CPU. A 4-minute song takes roughly 1-3 minutes on a recent Mac, longer on CPU-only machines. Stems are cached, so re-analyzing a song is fast.

Docker (CPU only): `docker compose up --build`, library goes to `~/Music/Teardown`.

## Getting songs in

1. **Drag and drop** any audio file onto the app (mp3, wav, flac, m4a, ogg, aiff).
2. **Paste a link** in the app: YouTube, YouTube Music, SoundCloud, Bandcamp, or a direct audio URL (uses yt-dlp).
3. **Browser extension**: one click on the page you're listening to.
4. **Command line**: `teardown analyze song.mp3` (add `--no-stems` for a fast rough pass).

Options (also in the app): `--piano on` when you know it's a piano recording, `--tempo-hint 140` if a tempo
comes out half or double what you hear, `--naming edm|song` to force section names.

Spotify and Apple Music streams are DRM-protected and can't be captured. Use a file you own or a public link.

### Browser extension (Chrome, Edge, Brave, Arc)

1. Go to `chrome://extensions` and turn on **Developer mode**.
2. Click **Load unpacked** and pick the `extension/` folder.
3. With `teardown serve` running, open a song page and click the Teardown icon, or right-click any page or link and choose **Tear down this song**.

The popup shows live progress and opens the result when it's done. The extension only talks to your own machine (`127.0.0.1:8765`); change the address under Settings if you run it elsewhere.

## Rebuilding in Ableton

Each song lands in `~/Music/Teardown/<Song> - Teardown/` (also downloadable as one zip):

```
Song Map.md                     key, tempo, form, chord chart, groove, instruments
analysis.json                   everything, machine-readable
Audio/00 Reference Mix [112 BPM].wav
Audio/01 Drums [112 BPM].wav     ...one per detected part
MIDI/All Parts (quantized).mid   every part on its own track, 16th grid
MIDI/All Parts (as played).mid   same, unquantized
MIDI/01 Drums.mid  02 Bass.mid  03 Melody (topline).mid  04 Lead Vocal.mid
     05 Synth Lead.mid  06 Chords.mid  07 Electric Piano Harmony.mid  08 Bass Guide (chord roots).mid
```

1. New Live Set at the song's BPM and time signature.
2. Drag `All Parts (quantized).mid` into Arrangement View at bar 1. It's a Type 1 MIDI file, so Live creates one track per part. If Live asks to import tempo and time signature, say yes.
3. Drag the `Audio` files to bar 1 (one per track) and **turn Warp off** on each clip. They're already padded to the grid.
4. Drums are mapped C1 kick, D1 snare, F#1 hat, so a default Drum Rack plays them.
5. Use the stems as a guide and mute each one as you replace it with your own sound.

Songs that drift in tempo (live drummers, rubato piano) get a tempo map in the MIDI so the grid follows the
performance; for those, drag `All Parts (as played).mid` and say yes to importing tempo. The kit starts at the
music, not after the file's leading silence.

## How it works

| Step | Method |
|---|---|
| Stems | Demucs `htdemucs_6s` (falls back to a harmonic/percussive split without PyTorch) |
| Tempo + beats | Exact tempo and phase by comb search on the drum stem. With drums: the tempo family whose 8th-note grid fits the hits (fixes 2:3 / 3:4 locks), octave nearest 130 BPM unless the slower reading has a real snare backbeat. Without drums: the octave nearest 90 BPM (stops ballads reading double-time). A phase-locked tracker follows drifting tempos; for drumless music its beat-to-beat jitter is smoothed so the tempo map moves like a player does |
| Downbeats + meter | Kick/bass onsets and harmonic change scored against each beat phase, 3/4 vs 4/4 |
| Key | Krumhansl-Kessler profile + diatonic fit of the detected chords + opening/closing chord |
| Chords | Beat-synchronous chroma (C3 and up, from non-bass stems) matched to 96 chord templates, bass stem for roots and inversions, HMM smoothing with a diatonic prior |
| Form | 4-bar phrases compared by chord sequence, instrumentation and timbre, then grouped; repeats get the same letter and are named Verse/Chorus/etc. by repetition and energy |
| Piano MIDI | ByteDance high-resolution piano transcription on the piano stem, on any stem the tagger hears as piano/keys, or on the whole mix for solo piano. Velocities and sustain pedal (CC64) included |
| Pitched MIDI | Spotify Basic Pitch (ONNX) per stem with per-stem decoding settings, then cleanup measured against ground truth: held notes that the model chops into pieces are re-joined (real re-attacks sit on the 8th grid, fragments don't), quiet overtone ghosts an octave/12th above a louder note are dropped, and bass notes split without an audible attack are re-joined |
| Melody vs chords | In each instrument stem, sustained chord blocks stay harmony; the single most melodic line through the rest is found by weighted interval scheduling (confidence, register, stepwise motion). The topline takes the vocal first and fills gaps with instrumental leads |
| Instrument names | Audio Spectrogram Transformer trained on AudioSet, run on the loudest stretches of each isolated stem and on each section, restricted to labels that fit the stem (a bass stem picks between electric, upright and synth bass) |
| Drum MIDI | Onsets classified by how much each band rises at the hit (sub, snare crack, hats), then quantized; hats masked by a snare are filled only when the bar's hat pattern is otherwise unbroken |

## Accuracy

`tests/make_test_song.py` synthesizes songs with known answers and `tests/evaluate.py` scores a kit against them. Current results on 6 variants (112 BPM E minor; 128 BPM Bb major; 84 BPM F# minor; 96 BPM 3/4; 100 BPM with human tempo drift; 93.5 BPM C major), all passing:

| Check | Result |
|---|---|
| Tempo, key, time signature | 6/6 |
| First downbeat | within 10 ms (35 ms on the drifting song) |
| Beats within 35 ms | ≥95% on every song |
| Chords per bar | 40/40 on every song |
| Section boundaries and names | 6/6 |
| Drum hits found | ≥99%, no false hits |

Note-level MIDI (a note counts when pitch matches and it starts within a 16th of the true note; F1 of precision and recall). The test songs carry a written melody (sung-style voice in verses, synth lead in choruses) sharing a stem with the pads:

| Part | F1 across the 6 songs | Before this cleanup (base song) |
|---|---|---|
| Melody (topline) | 0.73 to 0.89 | no melody track (0) |
| Harmony / pads | 0.87 to 0.91 | 0.34 (melody, pads and ghost notes in one file) |
| Bass | 0.92 to 0.98 | 0.82 |
| Isolated vocal line | 1.00 | |

The drifting-tempo song tracks 94% of beats within 35 ms; all misses are in its drumless intro and outro.

**Real piano** (MAESTRO test set, first 60 s of 4 pieces, note onset within 50 ms):

| | Before | Now |
|---|---|---|
| Note F1 (as played) | 0.52 to 0.73 | 0.96 to 0.99 |
| Notes found (recall) | 31% to 59% | 95% to 99% |
| Recall in the first 5 s | 40% to 69% | 88% to 97% |

**Synthetic piano songs** (ballad at 72, rubato ballad, pop at 112 and 96 with drift): tempo 4/4 (ballads
used to read 144), every beat within 50 ms, tempo maps as smooth as the performance (they used to jump
4-5 BPM per beat), notes 0.91 to 0.97 F1, key 3/4.

**EDM tempo** (36 GiantSteps tracks with corrected tempo annotations, weighted toward drum & bass, dubstep,
breaks and hip-hop): 29/36 exact, up from 12/36, and 20/20 on the band test songs, the 12-track EDM sample
and the real CC tracks. The tempo rule was
designed on half of these and confirmed on the other half before being applied to all.

```bash
python tests/make_test_song.py /tmp/t.wav --bpm 93.5 --major --transpose -5
teardown analyze /tmp/t.wav -o /tmp/out
python tests/evaluate.py /tmp/t.truth.json "/tmp/out/t - Teardown"
```

Synthetic songs are cleaner than real mixes. On real recordings expect solid tempo, key, form, drums and bass, a usable melody, and chords that are right most of the time but may pick an extension (maj7, sus) the band didn't play. Dense guitars still transcribe busier than played. Instrument names are best guesses from a general audio model: reliable for common sounds (drum kit, electric bass, acoustic guitar, piano, trumpet, strings), shakier for synths (a saw pad can read as "Organ"). Low-confidence names are shown greyed out. Treat the kit as a map to check by ear.

## Running it on a server

The Docker image ships with every model baked in (about 4.6 GB), so a fresh server never waits on downloads.
It needs about **8 GB of RAM** (a run peaks around 2 GB on a 90-second song, more for long songs, plus the
models held in memory) and benefits from more CPU cores: roughly 2 to 3 minutes per 90 seconds of audio on
2 cores, faster with more. It can't run on serverless platforms like Vercel (memory, package size and
job length).

```bash
docker build -t teardown .
docker run -d -p 8765:8765 -v /srv/teardown:/library \
  -e TEARDOWN_PASSWORD='choose-a-long-password' \
  -e TEARDOWN_URL_IMPORT=0 -e TEARDOWN_KEEP_DAYS=30 teardown
```

| Setting | Default | |
|---|---|---|
| `TEARDOWN_PASSWORD` | unset (open) | Password for the whole site (browser prompt, any username). Set it on anything reachable from the internet. |
| `TEARDOWN_URL_IMPORT` | `1` | `0` turns off link import. Video sites block most server IPs anyway; uploads always work. |
| `TEARDOWN_MAX_UPLOAD_MB` | `200` | Largest upload accepted. |
| `TEARDOWN_KEEP_DAYS` | `0` (forever) | Delete kits and cached stems older than this. |
| `PORT` | `8765` | Port to listen on. |

Put HTTPS in front of it (Caddy, a platform's load balancer, etc.). The browser extension works with a
server too: set the address and password under Settings in its popup.

## API

`teardown serve` exposes a small local API (used by the UI and extension):

| | |
|---|---|
| `GET /api/health` | engine availability |
| `POST /api/jobs` | multipart `file` (+ `title`, `stems`) |
| `POST /api/jobs/url` | `{"url": "...", "stems": true}` |
| `GET /api/jobs/{id}` | status, progress, message, result |
| `GET /api/library` / `GET /api/library/{slug}` | analyses |
| `GET /files/{slug}/{path}` | stems, MIDI, zip |

The server binds to 127.0.0.1 and rejects write requests from web pages, so a site you visit can't queue jobs on your machine; only the app itself and the extension can.

## Credits

[Demucs](https://github.com/facebookresearch/demucs) (Meta AI), [Basic Pitch](https://github.com/spotify/basic-pitch) (Spotify), [librosa](https://librosa.org), [yt-dlp](https://github.com/yt-dlp/yt-dlp), [mido](https://github.com/mido/mido).

For learning and remaking songs yourself. Respect the rights of the artists whose work you study.

MIT License.
