# Badminton Rally Analyzer: backend

The API and video-processing worker for the Badminton Rally Analyzer. A player uploads
a match video and gets back every **rally** (start/end time), which the app shows as
chapters to jump between. The web/mobile app lives in a separate repo and talks to this
one over HTTP.

How rallies are found: [TrackNetV3](https://github.com/qaz812345/TrackNetV3) locates the
shuttle in every frame, then rule-based detection groups "shuttle moving over your court"
into rallies.

For doubles it can also keep the **score**: the server of each rally is the winner of
the one before, and who serves can be read from where the players stand (an RTMO pose
model looks at the 3 s before each rally). Badminton's rules then decode who won every
point; the app asks the user about the few rallies the serves can't settle.

The API is built on the
[Full Stack FastAPI Template](https://github.com/fastapi/full-stack-fastapi-template):
FastAPI, SQLModel, PostgreSQL, Alembic migrations, JWT login, pytest.

> **Status: beta prototype.** Working end to end: upload → mark court → queue → the
> worker finds the rallies → `GET /videos/{id}/rallies`, rally corrections, thumbnail
> strips, reels (highlight edit lists), shuttle trajectories, exports, automatic
> scoring for doubles. Not yet: deployment.

## Repo layout

```
backend/             FastAPI API (the template's "app" package)
  app/
    api/routes/        endpoints: login, users, utils, health, videos, rallies, reels,
                       exports, score
    api/errors.py      errors with a machine-readable code (trajectory_missing, ...)
    models.py          database tables + API input/output models (SQLModel)
    crud.py            database operations, incl. video status changes
    media.py           ffprobe/ffmpeg helpers (video info, frames)
    trajectory.py      reads the per-video shuttle trajectory file
    thumbnails.py      finds the per-video thumbnail strip files
    export_snapshot.py what an export plays, fixed when it's requested (pure)
    scoring/           automatic scoring (pure Python): the rules decoder, evidence ->
                       decoder inputs, questions
    purge.py           deletes exported MP4s 7 days after they were requested
    core/              settings, database engine, password + token security
    alembic/versions/  database migrations
  tests/             pytest (incl. the worker loop, with a fake pipeline)
  scripts/           prestart (migrate + create admin), test, lint, format
worker/              processing: 512x288 analysis copy → TrackNet shuttle tracking → rally detection
  run_worker.py        the job loop: claims evidence jobs, then exports, then videos
  poses.py             RTMO player poses around serves (onnxruntime)
  score_evidence.py    per-rally evidence for scoring (serving side, set-ups, landing)
  evidence_job.py      one evidence job: poses + evidence for the rallies that need it
  court_geometry.py    court model + camera from the 4 corners (copied from research)
  reel_export.py       renders a reel export with ffmpeg (from the original upload)
  caption_image.py     text overlay images (Pillow), styled like the app; fonts/ (OFL)
  scoreboard_image.py  the score overlay's scoreboard image (Pillow)
  pipeline.py          one video in, rallies out (also a CLI)
  detector.py          detect_rallies(): v1 (rules) or v1.1 (rules + classifier + model boundaries)
  rally_features.py    v1.1's feature code (copied from research; inference only)
  models/<version>/    v1.1's trained models + meta.json (trained in research)
  benchmark.py         regression check on the labeled matches (benchmark/: their tracking + labels)
  trajectory_file.py   writes the shuttle trajectory file the API serves
  thumbnail_strip.py   makes the thumbnail strip (sprite sheets + index.json)
  backfill_thumbnails.py  thumbnail strips for videos analyzed before they existed
  tracknet/            TrackNetV3 inference code (MIT, see LICENSE there)
  ckpts/               model weights (not in git, see below)
compose.yml          local Postgres, Adminer (DB browser), Mailpit (test emails)
storage/             per video: original, thumbnails/, trajectory.json.gz, exports/, work/ (not in git)
```

The API and worker share one repo (and one uv environment) because the worker uses the
same database models. The worker's heavy packages (PyTorch, OpenCV) live in
`worker/pyproject.toml`, so the API alone doesn't need them.

## Setup (macOS, once)

You need [Homebrew](https://brew.sh), [Docker Desktop](https://www.docker.com/products/docker-desktop/)
and [uv](https://docs.astral.sh/uv/) (`brew install uv`). uv installs Python 3.14 itself.

```bash
brew install ffmpeg fribidi icu4c pkgconf  # fribidi, icu4c: Thai text in exported reels
cd badminton-backend
cp .env.example .env          # development defaults; edit if you like
# PyICU (line breaks in text overlays) has no wheels: uv builds it against ICU.
# Point it at Homebrew's ICU, and keep conda off PATH for this command (conda's own
# icu-config wins otherwise, linking an ICU that only exists inside conda):
PATH=$(echo "$PATH" | tr ':' '\n' | grep -v -i conda | paste -sd: -) \
  PKG_CONFIG_PATH="$(brew --prefix icu4c)/lib/pkgconfig" \
  uv sync --all-packages      # API + worker dependencies into .venv/
```

Check: `uv run --package worker python -c "import icu; print(icu.ICU_VERSION)"`
prints Homebrew's ICU version (79.1 when this was written). After `brew upgrade
icu4c` changes the major version, rebuild it the same way with `uv pip install
--python .venv --no-cache --reinstall pyicu==2.17` (uv's cache keeps the old build).
Linux: `apt install libicu-dev pkg-config` before `uv sync`.

**Model weights** (only needed for processing). Download `TrackNet_best.pt` from the
[TrackNetV3 README](https://github.com/qaz812345/TrackNetV3) into `worker/ckpts/`, or copy
it from the research folder:

```bash
cp ../badminton-test/TrackNetV3/ckpts/TrackNet_best.pt worker/ckpts/
```

For automatic scoring, also the RTMO-s pose model (OpenMMLab, Apache-2.0), see
`worker/ckpts/README.md`:

```bash
cp ../badminton-test/TrackNetV3/third_party/Good-Badminton/weights/rtmo-s_8xb32-600e_body7-640x640-dac2bf74_20231211.onnx worker/ckpts/
```

It runs with onnxruntime: CoreML on a Mac, CUDA on an NVIDIA PC (`onnxruntime-gpu`
1.32 needs CUDA 13 and cuDNN 9; with an older CUDA it falls back to the CPU).

## Run

```bash
# 1. Database etc. (Docker Desktop must be running)
docker compose up -d

# 2. Create/upgrade the tables and the admin user (after every pull with new migrations)
cd backend
uv run bash scripts/prestart.sh

# 3. API with auto-reload
uv run fastapi dev

# 4. In a second terminal, from the repo root: the worker that processes videos
#    and renders exports (the export line is for Thai text, see The worker)
export DYLD_FALLBACK_LIBRARY_PATH=/opt/homebrew/lib:/usr/local/lib:/usr/lib
uv run --package worker python worker/run_worker.py
```

- **API docs:** http://localhost:8000/docs. Click **Authorize** and log in with
  `FIRST_SUPERUSER` / `FIRST_SUPERUSER_PASSWORD` from `.env` (default
  `admin@example.com` / `changethis`), or create an account with `POST /users/signup`.
- **Database browser (Adminer):** http://localhost:8080. System PostgreSQL, server `db`,
  user `postgres`, password `POSTGRES_PASSWORD` from `.env`, database `app`.
- **Emails (password reset) land in Mailpit:** http://localhost:8025

Postgres listens on **port 5433** on your Mac (not the usual 5432), so it can't clash
with a Postgres installed directly on the machine.

`docker compose down` stops the services and keeps the data; `docker compose down -v`
also deletes the database.

## API

All endpoints are under `/api/v1` and need a login token
(`Authorization: Bearer <token>` from `POST /api/v1/login/access-token`), except
`/videos/{id}/file`, which uses a signed link instead (see below). Users only see their
own videos; the superuser sees all.

| Endpoint | What it does |
|---|---|
| `POST /videos/` | Upload a video (multipart, field `file`). Max 2 GB (413, refused before the upload is read; 411 without `Content-Length`) and 60 minutes (422) |
| `GET /videos/` | Your videos, newest first: `{data, count}` (`count` = all of them, for paging with `skip`/`limit`). Superusers: `?all=true` for everyone's (403 for others) |
| `GET /videos/{id}` | Status `uploaded → queued → processing → done / failed`, progress, duration, fps, displayed width/height, court, `court_out_of_frame` warning, `rally_count`, `play_seconds` (total rally time), `failure_reason` when failed |
| `DELETE /videos/{id}` | Delete a video with its rallies and files (yours, or any as a superuser). 409 while it's being processed |
| `GET /videos/{id}/frame?t=1` | JPEG frame for marking the court |
| `PUT /videos/{id}/court` | 4 court corners as fractions of the frame, order far-left, far-right, near-right, near-left. 0-1 is inside the frame; corners may be off-screen (see below). Not allowed while queued/processing. |
| `POST /videos/{id}/process` | Queue for processing (409 if already queued or no court yet; done/failed videos can be queued again). At most 2 of a user's videos queued or processing at once (429) |
| `GET /videos/{id}/rallies` | `{data: [{id, number, start, end, duration}], count}`, seconds, `number` = 1, 2, 3... in time order |
| `POST /videos/{id}/rallies` | Add a rally `{start, end}` (rally corrections, see below) |
| `PUT /videos/{id}/rallies/{rally_id}` | Set a rally's `{start, end}` |
| `DELETE /videos/{id}/rallies/{rally_id}` | Delete a rally |
| `POST /videos/{id}/rallies/{rally_id}/split` | Split it in two at `{at}` seconds |
| `POST /videos/{id}/rallies/merge` | Merge two neighbouring rallies `{rally_ids: [a, b]}` into a new one |
| `GET /videos/{id}/thumbnails-url` | Signed links (12 h) to the thumbnail strip: `{index_url, sheet_urls, expires_at}`. 404 with `code: "thumbnails_missing"` before it exists |
| `GET /videos/{id}/thumbnails/{name}?token=...` | `index.json` or a sheet (`sheet_000.jpg`) |
| `GET /videos/{id}/trajectory?start=&end=` | Shuttle position for every frame in that time range (max 600 s): `{fps, start, end, points: [{frame, t, visible, x, y}]}`, x/y as fractions like the court. 404 with `code: "trajectory_missing"` for videos analyzed before trajectories were saved. Still saved for every video; nothing in the app depends on it now |
| `GET /videos/{id}/reel` | The video's reel (one per video), or 404 with `code: "reel_missing"` if it has none yet |
| `PUT /videos/{id}/reel` | Create or save it: `{title, edit, updated_at}`. `updated_at: null` creates it (201); the `updated_at` you loaded updates it (200, replaces title and edit list). Anything else (it now exists, changed or was deleted meanwhile): 409 with `code: "reel_changed"`, reload |
| `POST /videos/{id}/reel/exports` | Export the reel to an MP4 `{quality, format}` (quality `720p` or `1080p`, default 720p; format `16:9`, `9:16` or null for the reel's) (201, queued). What's rendered is fixed now (later edits don't change it): the segments in order. 404 `reel_missing`; 409 no clips, or this reel is already exporting; 422 1080p from a smaller video; 429 three exports of yours already queued/processing |
| `GET /videos/{id}/reel/exports` | The video's exports, newest first: status, progress, size, `filename`, `expires_at` (7 days after the request) |
| `GET /exports/{id}` | One export (poll for status/progress; `failure_reason` when failed) |
| `GET /exports/{id}/download` | Signed link to the finished MP4 `{url, filename, expires_at}`; 409 not done, 410 expired |
| `GET /exports/{id}/file?token=...` | The MP4 as an attachment (`Content-Disposition`), Range supported |
| `POST /exports/{id}/retry` | Try a failed export again: the same snapshot (edits since don't change it), same `created_at` / `expires_at`. 409 not failed or this reel is already exporting; 410 expired; 429 like creating one |
| `DELETE /exports/{id}` | Delete an export and its file (soft); stops a render in progress |
| *deprecated* `GET /videos/{id}/reels`, `POST /videos/{id}/reels`, `GET`/`PUT`/`DELETE /reels/{id}` | The old several-reels-per-video API, kept until the frontend has switched. `POST` is now get-or-create: it returns the existing reel (200) instead of making a second one |
| `GET /videos/{id}/file-url` | A temporary link (12 h) for playing the video |
| `GET /videos/{id}/file?token=...` | The video file; supports Range requests (seeking) |

`GET /health` (no login): database reachable, number of queued and processing videos,
and how long the oldest queued one has waited; 503 if the database is down. Queued
videos piling up with nothing processing means no worker is running.

Plus the template's endpoints: login, password recovery, signup, `/users/me`, user
admin, health check.

**Error codes.** Errors are `{"detail": "..."}` as usual. The few the app reacts to with
something other than showing the message also carry a `code`
(`{"detail": "...", "code": "trajectory_missing"}`); match on the code, never the text.

**Reels** are non-destructive highlight edits: the original video is never changed; a
reel is an edit list the app plays back. Segment times are seconds in the original
video; overlay times are seconds of the reel itself.
For the beta a video has one reel (enforced by the database: a unique index on
`video_id` over reels that aren't deleted).

```jsonc
{
  "version": 6,
  "format": "16:9",           // or "9:16"
  "segments": [               // in playback order: the reel is these, one after another
    {"id": "c3", "start": 71.0, "end": 94.0, "slow_mo": false, "rally_id": 271},
    {"id": "c3b", "start": 80.5, "end": 84.0, "slow_mo": true, "rally_id": 271},  // a replay
    {"id": "x1", "start": 744.0, "end": 752.0, "slow_mo": false, "rally_id": null} // footage
  ],                                                                               // outside rallies
  "overlays": [               // drawn in list order (later on top)
    {"id": "o1", "type": "text", "text": "What a smash", "start": 12.0, "end": 15.0,
     "x": 0.5, "y": 0.85, "size": 0.06}   // reel seconds; centre and text height as
  ]                                       // fractions of the output frame
}
```

A reel is a flat list of segments (Editor v2): stretches of the original video, played
in list order. Segment times are seconds in the original video, stored to 0.1 s, at
least 0.3 s long, inside the video (0.1 s tolerance). Segments may overlap in source
time (a replay), at most 200 per reel. `id` is the app's (unique within the reel).
`rally_id` is a label only: null for footage from outside the rallies, and a rally
that no longer exists reads as null (its footage keeps playing).

Overlays (at most 20) are on the reel's own timeline: `start`/`end` are seconds of
the reel (segments back to back, slow-mo counted double), stored to 0.1 s, at least
0.3 s long. `x`, `y` are the centre as fractions (0-1) of the output frame, so the
same overlay works in 16:9 and 9:16 and at any quality; `size` is the text height
(font size) as a fraction of the output frame's height (0.03-0.15, default 0.06).
Saving clamps overlays to the reel's length: one running past the end is cut there,
one starting too late keeps the last 0.3 s (a reel without segments keeps them as
they are). Types: `"text"` (`text`, up to 80 characters) and `"score"`: the match's
scoreboard (team names, games, points, serving dot), with no stored content. An
export fills in the numbers when it renders, from the score at the source time of
the footage underneath: during a rally the score going into it, after the rally's end
the score after it (like TV), after the match the final score, before the match
nothing. A corrected score shows up in the next export by itself. One scoreboard per
reel: several `"score"` items (parts) are fine, as long as they don't overlap in time.
Rejected with 422 (with the usual `loc`, e.g. `["body","edit","segments",2,"end"]`,
`["body","edit","overlays",0,"text","size"]`): segments shorter than 0.3 s,
backwards, past the end of the video, repeated ids; overlays shorter than 0.3 s,
outside 0-1, size out of range, more than 20, text over 80 characters, unknown
types; unknown fields; `version` other than 6.

Older versions were converted by migrations: v1 (one `trim_start`/`trim_end` per clip)
→ v2 pieces with lead-in/out; v2 → v3 restored breaks as anchors; v3 → v4 deleted
footage as cuts; v4 → v5 each reel became exactly the segments its "Rallies only"
playback played (pieces with their lead, and restored breaks as unlabelled segments),
in the same order, times rounded to 0.1 s; v5 → v6 captions (source time) became text
overlays on the reel's timeline where the export showed them (x 0.5, y 0.85, size
0.06), and export snapshots' captions became overlays too.

**Rally corrections** (add, edit, delete, split, merge) each return what changed:

```jsonc
{
  "added": [{"id": 3477, "number": 2, "start": 6.0, "end": 8.0, "duration": 2.0}],
  "updated": [{"id": 3474, "number": 1, "start": 2.0, "end": 6.0, "duration": 4.0}],
  "deleted": [],
  "rallies": [ /* the whole list, renumbered in time order */ ]
}
```

- Rallies can't overlap (touching is fine): 409 otherwise. Merge only takes neighbours.
  Not allowed while the video is queued or processing (409): re-analysis replaces all
  rallies.
- Reels aren't changed: their segments are times in the video. A deleted rally's
  segments (also after a merge or re-analysis, which replace rallies) keep playing,
  their `rally_id` reads as null; an editor that has the reel open isn't disturbed.
- Every change is logged in the `correction` table with the detector's original bounds
  (kept on each rally as `detected_start`/`detected_end`), the new bounds and who made
  it: detector output vs. the user's correction, for training a better detector later.
- Re-analyzing a video replaces all its rallies (corrections included) with the
  detector's.

**Thumbnail strip.** One 160 px wide frame per second, in sprite sheets of 10 x 10
tiles. Fetch `index_url` first:

```json
{"version": 1, "interval": 1.0, "count": 425, "tile_width": 160, "tile_height": 90,
 "columns": 10, "rows": 10, "sheets": ["sheet_000.jpg", "sheet_001.jpg", "..."]}
```

The frame at `t` seconds is tile `i = floor(t / interval)` (up to `count - 1`): in sheet
`i // (columns * rows)` (its URL is `sheet_urls[...]`), at column `i % columns`, row
`(i // columns) % rows`. Several sheets rather than one tall image: an hour would be one
1600 x 32,400 image, more than phones decode reliably, and the app can load only the
sheets near the playhead.

**Why `file-url`:** a browser `<video src="...">` can't send the `Authorization` header.
Instead of putting the 8-day login token in a URL (where it ends up in logs and
history), the frontend asks for a short-lived link that only works for that one video.

Example with curl (uses `jq`: `brew install jq`):

```bash
B=http://localhost:8000/api/v1
TOKEN=$(curl -s -X POST $B/login/access-token \
  -d "username=admin@example.com&password=changethis" | jq -r .access_token)
H="Authorization: Bearer $TOKEN"

curl -H "$H" -F file=@match.mp4 $B/videos/                  # copy the "id"
ID=<paste id>
curl -H "$H" "$B/videos/$ID/frame?t=1" -o frame.jpg
curl -H "$H" -X PUT $B/videos/$ID/court -H 'content-type: application/json' \
  -d '{"corners": [[0.478,0.347],[0.777,0.369],[0.930,0.943],[0.054,0.781]]}'
curl -H "$H" -X POST $B/videos/$ID/process
curl -H "$H" $B/videos/$ID/rallies
```

### Automatic scoring (doubles)

Score tracking is for doubles only (422 `not_doubles` otherwise). Turn it on when
uploading (form fields `match_type=doubles`, `track_score=true`, optionally
`near_name`, `far_name`, `first_server`) or later with `PATCH /videos/{id}`. After the
video is processed, the worker reads each rally's serve (a short "evidence" job, ~4 s
per video-minute on a T4 GPU). Then:

```bash
# the match's first and last rally (warm-up before and practice after don't count)
curl -H "$H" -X PATCH $B/videos/$ID -H 'content-type: application/json' \
  -d '{"match_start_rally_id": 101, "match_end_rally_id": 152}'
curl -H "$H" $B/videos/$ID/score/questions   # "real rally?", "missed point?", "last point?"
curl -H "$H" -X POST $B/videos/$ID/score/answers -H 'content-type: application/json' \
  -d '{"answers": [{"kind": "last_point", "rally_id": 152, "answer": "far"}]}'
curl -H "$H" $B/videos/$ID/score              # every point's winner and the score after it
curl -H "$H" -X PUT $B/videos/$ID/score/rallies/120 -H 'content-type: application/json' \
  -d '{"winner": "near"}'                     # flip a point; the rest follows
```

Teams are `near` / `far`: the side each team is on when the match starts (they keep
the name after changing ends). `score_status` on the video says what's next: `off`,
`needs_bounds`, `needs_check` (open questions) or `ready`. Rally corrections, new
bounds and confirmed "maybes" re-decode the score by themselves; changed or new
rallies get their serves read by another short worker job. Every answer and flipped
point is logged in `score_answer` (training data). How it works and how accurate it is:
research EXPERIMENTS.md, experiments 9 and 10.

## Tests and checks

```bash
cd backend
uv run bash scripts/test.sh     # pytest + coverage report (htmlcov/index.html)
uv run bash scripts/lint.sh     # mypy (strict), ty, ruff
uv run bash scripts/format.sh   # auto-format
```

Tests use a separate database, `app_test` (created by `scripts/initdb/` when the
Postgres volume is first made), so they never touch your development data. Uploaded test
videos go to a temporary folder. GitHub Actions runs lint + tests on every push to `main`
and on pull requests, and fails below 90% coverage.

The worker's own tests (failure checks, the analysis copy, the v1.1 detector against
research's reference output) need OpenCV and scikit-learn, which CI doesn't install;
run them locally from the repo root:

```bash
uv run pytest worker/tests -q
```

Before and after changing anything in rally detection, run the benchmark on the 4
labeled matches (stored tracking, no GPU needed; prints missed / fake / maybes /
accurate per detector, with the difference from the saved baseline):

```bash
uv run --package worker python worker/benchmark.py
uv run --package worker python worker/benchmark.py --save-baseline   # after an intended change
```

## Database changes (migrations)

After changing a table in `backend/app/models.py`:

```bash
cd backend
uv run alembic revision --autogenerate -m "Add xyz to video"
# read the generated file in app/alembic/versions/, then:
uv run alembic upgrade head
```

## The worker

```bash
export DYLD_FALLBACK_LIBRARY_PATH=/opt/homebrew/lib:/usr/local/lib:/usr/lib  # macOS
uv run --package worker python worker/run_worker.py                  # until Ctrl+C
uv run --package worker python worker/run_worker.py --once           # wait for one job, then exit
uv run --package worker python worker/run_worker.py --batch-size 16  # on an NVIDIA GPU
```

**Why the `DYLD_...` line (macOS):** export text overlays are drawn with Pillow, and Thai
needs its complex text layout (raqm), which loads FriBiDi at runtime. Pillow looks for
it only on the default library path, which doesn't include Homebrew's
`/opt/homebrew/lib`. The worker refuses to start without it, with this hint.
`scripts/test.sh` sets it itself. On Linux: `apt install libfribidi0` (ffmpeg's
packages usually bring it already).

**Restart the worker after switching branches or pulling.** It loads the code once;
mixing an old loop with new code on disk crashed it once.

It checks the queue every 5 s (`--poll`). Queued **evidence jobs** go first (serve
reads for scoring: seconds, someone is waiting for their score), then **exports**
(seconds to minutes; see "Reel exports" below). Otherwise it takes the oldest queued
video and sets it to
`processing` → `done` (rallies saved) or `failed` (with the error in `error`).
The rally detector comes from `DETECTOR_VERSION` in `.env` (`v1.1` by default, `v1` for
the old rules); each video records the version that made its rallies, and
re-analyzing a video (`POST /videos/{id}/process`) uses the current one.
Reprocessing a video replaces its old rallies, in the same transaction that marks it
done, so the app never sees half-saved results. A failed reprocess keeps the old ones.

You can run several workers at once, on one machine or on several machines using the
same database:

- **Each job goes to exactly one worker.** Claiming uses `SELECT ... FOR UPDATE SKIP
  LOCKED`: the row is locked while one worker claims it, and the others skip it and take
  the next video instead of waiting.
- **Heartbeat.** While a job runs, a background thread updates the video's `progress`
  and `updated_at` every 5 s, using the database's clock (not each machine's, which may
  differ).
- **Crashed workers.** Before claiming, every worker re-queues videos whose heartbeat is
  older than 2 minutes (`--stale-after`). After 3 attempts the video is marked `failed`
  instead, so a video that crashes the worker every time doesn't loop forever.
- **Claim token.** Each claim gets a new `claim_id`, and a worker only writes while the
  video's `claim_id` is still its own. A worker that was wrongly declared dead (laptop
  asleep) stops when it wakes up instead of overwriting the other worker's results.
- **Ctrl+C** puts the current video straight back in the queue.

Intermediate files go to `storage/<video id>/work/`. Two outputs for the app are moved
to `storage/<video id>/` just before the video is marked done, so "done" always comes
with them (a failed run keeps the old ones):

- `thumbnails/`: the thumbnail strip, made from the 720p analysis copy right after the
  downscale (~3 s for 7 minutes; ~320 KB per sheet of 100 tiles).
- `trajectory.json.gz`: the shuttle position per frame (visible + x/y as fractions,
  gzipped JSON, ~50 KB for 21 minutes).

Videos analyzed before thumbnails existed get them from the backfill command (needs
ffmpeg, not torch; safe to run while workers run, and to run again):

```bash
uv run --package worker python worker/backfill_thumbnails.py --dry-run   # what's missing
uv run --package worker python worker/backfill_thumbnails.py             # make them
uv run --package worker python worker/backfill_thumbnails.py --video <id> --force
```

### Reel exports

`POST /videos/{id}/reel/exports` fixes what to render (the *snapshot*, see
`app/export_snapshot.py`) and queues it; the worker renders it with one ffmpeg run
(`worker/reel_export.py`) from the **original upload**, not the 512x288 analysis copy:

- What plays is the reel's segments in order, slow-mo ones at half speed (video
  `setpts` x2, audio `atempo` 0.5). Exports keep the snapshot they were made with
  (migrations only convert its format).
- Each piece is cut frame-accurately (input seeking + re-encode, no stream copy) and
  joined with the concat filter. 16:9 is scaled to 1280x720 / 1920x1080 (letterboxed
  if the original isn't 16:9); 9:16 is centre-cropped, then scaled to 720x1280 /
  1080x1920. 1080p only for an original that is at least 1080p.
- Text overlays are images drawn with Pillow (Manrope ExtraBold, Noto Sans Thai for
  Thai; bundled in `worker/fonts/` with their OFL licenses) at their size for the
  export's resolution, overlaid while they're on, in list order: light text on a dark
  rounded box, centred on (x, y) and kept inside a small safe margin (3% of the
  shorter side). Emoji aren't drawn (no bundled font has them).
- Score overlays: when the worker takes the export, it reads the video's current score
  and cuts each score overlay into pieces with fixed numbers, following the source
  time of the clip under it (`backend/app/scoring/scoreboard.py`). Each piece is drawn
  with Pillow in the app's scoreboard style (`worker/scoreboard_image.py`). Without a
  usable score (scoring off, match not confirmed) the board isn't drawn.
- Long text wraps where the browser would wrap it: ICU's line breaking (PyICU), which
  breaks Thai, written without spaces, between dictionary words. A fixture shared
  with the frontend (`backend/tests/fixtures/line_breaks/`, made with the browser's
  `Intl.Segmenter`) keeps the two in step.
- H.264 CRF 20, yuv420p, `+faststart`; AAC audio (a silent track if the original has
  none). No `-r`: frames keep their timestamps, so variable-frame-rate phone video
  keeps its timing.
- Same claim/heartbeat/attempt rules as videos. Deleting an export (or its video)
  stops a running render.

Files live in `storage/<video id>/exports/` and are deleted 7 days after the request
(`expires_at` in the API) by the purge command. Run it regularly (cron, launchd):

```bash
cd backend && uv run python -m app.purge   # safe to run any time, and again
```

**Log lines.** One line per phase, prefixed with the video's short id so jobs from
several workers can be told apart:

```
[588c9f87] claimed: clipped_vid.mp4, 1.1 min, attempt 1/3
[588c9f87] prepared: 1280x720, 30.00 fps, 1.1 min (downscale 6s, thumbnails 1s)
[588c9f87] tracking 10%        ... one line per 10%
[588c9f87] detecting rallies (tracking took 41s)
[588c9f87] done: 6 rallies (0.3 min of play) in 48s
```

or `failed: <reason> (<technical details>)`, `lost: ...` (another worker took over) or
`stopped (Ctrl+C)`. Problems with the video are logged in one line; unexpected errors
(bugs) also log their traceback.

**Failure reasons.** A failed video gets a short `failure_reason` for the user, and the
technical details in `error` (database and logs only, never in the API: it can contain
server paths):

| `failure_reason` | When |
|---|---|
| Couldn't read this video | ffmpeg/OpenCV can't decode it |
| Court not visible | The shuttle is inside the marked court in under 5% of frames (real matches: 25-94%; wrong corners: 0-6%) |
| Processing kept stopping on this video | The worker stopped responding 3 times on it |
| Something went wrong while processing this video | Anything else (a bug: see the worker log) |

## Run the pipeline directly (no API)

Useful for testing detection on one video. Takes about half the video's length on an
Apple Silicon Mac (7-min match: 3.7 min; 21-min match: 10.6 min).

```bash
uv run --package worker python worker/pipeline.py ../badminton-test/match4_720.mp4 \
  --corners "0.478125,0.347222 0.777344,0.369444 0.930469,0.943056 0.053906,0.780556"
```

It prints the rallies and writes intermediate files (720p video, shuttle CSV, court.json,
rallies.json) to `worker/output/<video name>/`. Use `--batch-size 16` on an NVIDIA GPU.

**Where the time goes** (match 4, 7.1 min of 720p video, M-series Mac):

| Phase | Time |
|---|---|
| Count frames | 3 s |
| Background (median) image | 10 s |
| Model load | < 1 s |
| Shuttle tracking | ~210 s |
| Rally detection | < 0.1 s |

The background image is the median of 300 frames, read front to back
(`MEDIAN_SAMPLES` in `worker/tracknet/infer.py`). TrackNet's own version seeks to
~1800 frames and took 124 s and 15 GB of memory for the same video, with no
accuracy benefit: same score on match 4, and 72 of 73 rallies unchanged on match 5.
Below ~150 frames, accuracy started to drop.

## Configuration

Settings come from `.env` (see `.env.example` for all of them). The main ones:

| Variable | Default | |
|---|---|---|
| `SECRET_KEY` | `changethis` | Signs login tokens and file links. **Change for anything public.** |
| `FIRST_SUPERUSER` / `_PASSWORD` | `admin@example.com` / `changethis` | Admin account created by `prestart.sh` |
| `DATABASE_URL` | Docker Postgres on port 5433, database `app` | |
| `TEST_DATABASE_URL` | same server, database `app_test` | Used only by tests |
| `STORAGE_DIR` | `storage/` | Uploaded videos |
| `FRONTEND_HOST` | `http://localhost:5173` | Allowed by CORS (the Vite dev server) |
| `FILE_TOKEN_EXPIRE_MINUTES` | 720 | How long `file-url` links work |
| `MAX_UPLOAD_BYTES` | 2000000000 | Largest upload (2 GB, as phones count it) |
| `MAX_VIDEO_MINUTES` | 60 | Longest video |
| `MAX_ACTIVE_VIDEOS_PER_USER` | 2 | Videos one user can have queued or processing at once |
| `MAX_ACTIVE_EXPORTS_PER_USER` | 3 | Reel exports one user can have queued or processing |
| `EXPORT_RETENTION_DAYS` | 7 | Exported MP4s are deleted this long after the request (`app/purge.py`) |

`.env` is gitignored: never commit real secrets. With `FASTAPI_ENV=development` the
`changethis` defaults only cause warnings; without it the app refuses to start with them.

## Using it from the frontend

- The OpenAPI schema is at `http://localhost:8000/api/v1/openapi.json`. Generate the
  TypeScript client from it in the frontend repo rather than writing types by hand.
- All times are seconds (float). Court coordinates are fractions of the video's
  displayed `width`/`height`: 0-1 is inside the frame.
- **Off-screen court corners.** A phone on a tripod often cuts off a near corner, so
  the court-tapping screen should show a gray margin around the frame (like the
  research tool `pick_court.py`) where those corners can be tapped. A tap in the margin
  is just a fraction below 0 or above 1. The backend decides what that means; the app
  only shows the result:

  | Furthest corner outside the frame | API |
  |---|---|
  | up to 10% (-0.1 to 1.1) | accepted, `court_out_of_frame: false` |
  | up to 30% (-0.3 to 1.3) | accepted, `court_out_of_frame: true`: tell the user "part of your court is out of frame, results may be less accurate" and let them continue or re-mark |
  | further | 422: a mis-tap, not a court |

  `court_out_of_frame` is on every video response, so any screen can show it. The
  limits are `COURT_MARGIN_OK` / `COURT_MARGIN_MAX` in `backend/app/models.py`.
- Play a video with `<video src={API_HOST + fileUrl.url}>` from `GET /videos/{id}/file-url`.
  Fetch the court frame with the login header (e.g. into a blob URL).

## Recording tips for good results

Camera on a tripod **behind the baseline**, as high as possible, landscape, with the
**whole court in frame** (both baselines). Tracking breaks badly when part of the court
is outside the frame.

## Troubleshooting

- **`ffprobe not found` / `ffmpeg not found`**: `brew install ffmpeg`.
- **`Cannot connect to the Docker daemon`**: start Docker Desktop.
- **`connection refused` on port 5433**: `docker compose up -d`.
- **`relation "video" does not exist`** or **`column video.claim_id does not exist`**:
  run `uv run bash scripts/prestart.sh` in `backend/` (applies new migrations).
- **Videos stay `queued`**: the worker isn't running (`worker/run_worker.py`).
- **Exports stay `queued`**: same, or the worker was started before exports existed
  (restart it).
- **Worker says "Not starting: Pillow has no complex text layout (raqm)"**:
  `brew install fribidi` and set `DYLD_FALLBACK_LIBRARY_PATH` (see The worker).
- **A video failed with `FileNotFoundError ... TrackNet_best.pt`**: copy the model weights
  into `worker/ckpts/` (see Setup), then queue the video again.
- **Score shows `evidence: failed` ("The pose model isn't installed on the worker")**:
  copy the RTMO model into `worker/ckpts/` (see Setup); any change to the video's
  score (e.g. `PATCH` with `{"track_score": true}`) queues the job again.
- **Score stays `evidence: pending`**: the worker isn't running, or was started before
  scoring existed (restart it).
- **A different Python environment is active** (uv warns that `VIRTUAL_ENV` doesn't
  match): harmless, uv uses the project's `.venv`. Run `deactivate` to silence it.
- **VS Code shows "Unable to import ..."**: *Python: Select Interpreter* →
  `badminton-backend/.venv`.

## Why Docker only for the database

Docker on a Mac runs Linux in a virtual machine that can't use the Apple GPU, so shuttle
tracking inside a container would run on the CPU, several times slower. The API and
worker therefore run directly on the machine with uv; only Postgres, Adminer and Mailpit
run in Docker. Containers for the API and a CUDA worker come with deployment.

## Credits

- [Full Stack FastAPI Template](https://github.com/fastapi/full-stack-fastapi-template)
  by Sebastián Ramírez, MIT license (`backend/TEMPLATE_LICENSE`)
- [TrackNetV3](https://github.com/qaz812345/TrackNetV3), MIT license
  (`worker/tracknet/LICENSE`)
- RTMO pose model ([OpenMMLab](https://github.com/open-mmlab/mmpose), Apache-2.0), the
  file shipped by [Good-Badminton](https://github.com/yo-WASSUP/Good-Badminton);
  inference ported from [rtmlib](https://github.com/Tau-J/rtmlib) (Apache-2.0) in
  `worker/poses.py`
