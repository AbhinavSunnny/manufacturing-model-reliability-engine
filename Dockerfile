# Manufacturing Model Reliability Engine — FastAPI serving image.
# Base: python:3.11-slim (multi-arch; resolves natively to linux/arm64 on
# Apple Silicon). Single-stage build — all dependencies are pure wheels.

FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH="/app/backend:/app"

WORKDIR /app

# Install the curated serving-runtime dependencies (28 pinned packages).
# xgboost is installed CPU-only from a patched copy of the official Linux
# ARM64 wheel: its metadata declares nvidia-nccl-cu12 as a hard dependency on
# Linux, which pulls a ~1 GB CUDA runtime that CPU-only inference never uses.
# We download the official wheel, strip that single Requires-Dist line, and
# install the result -- keeping xgboost pinned at 3.2.0 with only numpy and
# scipy declared (its real runtime deps). The compiled code is untouched.
COPY requirements.txt ./
RUN <<'EOT'
set -eu

# 1. Install everything except xgboost (numpy, scipy, etc.), normally.
pip install --no-cache-dir $(grep -v '^xgboost==' requirements.txt)

# 2. Download the official xgboost 3.2.0 wheel for this platform (linux/arm64).
pip download --only-binary=:all: --no-deps --no-cache-dir --dest /tmp/xgbw xgboost==3.2.0

# 3. Verify the wheel version/platform, then write a patched copy with only
#    the nvidia-nccl-cu12 Requires-Dist line removed (everything else kept).
python - <<'PY'
import glob, re, zipfile, pathlib

src = glob.glob('/tmp/xgbw/xgboost-3.2.0-*.whl')[0]
name = pathlib.Path(src).name
assert '3.2.0' in name, f'unexpected version: {name}'
assert 'aarch64' in name, f'not the Linux ARM64 wheel: {name}'
print('downloaded wheel:', name)

outdir = pathlib.Path('/tmp/xgbw/patched')
outdir.mkdir(exist_ok=True)
dst = outdir / name

with zipfile.ZipFile(src, 'r') as zin, zipfile.ZipFile(dst, 'w') as zout:
    for item in zin.infolist():
        data = zin.read(item.filename)
        if item.filename.endswith('.dist-info/METADATA'):
            text = data.decode('utf-8')
            new = re.sub(r'(?m)^Requires-Dist: nvidia-nccl-cu12[^\n]*\n', '', text)
            assert new != text, 'NCCL Requires-Dist line not found in METADATA'
            assert 'Requires-Dist: numpy' in new, 'numpy dependency lost'
            assert 'Requires-Dist: scipy' in new, 'scipy dependency lost'
            data = new.encode('utf-8')
        zout.writestr(item, data)
print('patched wheel:', dst)
PY

# 4. Install the patched wheel (still xgboost==3.2.0). No --no-deps, so pip
#    resolves from the patched metadata: if the NCCL line were still present,
#    the CUDA runtime would be pulled and the build would expose it.
pip install --no-cache-dir /tmp/xgbw/patched/xgboost-3.2.0-*.whl

# 5. Remove the downloaded and patched wheels so they don't bloat the image.
rm -rf /tmp/xgbw
EOT

# Copy the FastAPI backend and the shared ml/ package. Model artifacts and
# raw data are excluded via .dockerignore and mounted read-only at runtime.
COPY backend/ ./backend/
COPY ml/ ./ml/

# Serve from backend/ so `app` resolves as a top-level package (the app's
# own sys.path handling makes `ml` importable from /app).
WORKDIR /app/backend

# Run as a non-root user.
RUN useradd --create-home --uid 10001 appuser
USER appuser

EXPOSE 8000

# Liveness probe: /live always returns 200 while the process is up. Readiness
# is served separately at /ready (503 until the models are loaded).
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/live', timeout=3)"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
