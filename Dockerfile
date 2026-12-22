# Stage 1: Build the React + Vite frontend
FROM node:20-slim AS frontend-builder

WORKDIR /build/frontend
COPY web/frontend/package.json web/frontend/package-lock.json ./
RUN npm ci
COPY web/frontend/ ./
RUN npm run build

# Stage 2: FastAPI backend + Tesseract (tel/eng/osd) + Noto Telugu font + built SPA
FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    CLEARDOC_ENV=production \
    CLEARDOC_COOKIE_SECURE=true \
    CLEARDOC_FRONTEND_DIST=/app/frontend/dist \
    CLEARDOC_TELUGU_FONT_PATH=/app/NotoSansTelugu-Regular.ttf \
    CLEARDOC_MAX_UPLOAD_MB=25

RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    tesseract-ocr-tel \
    tesseract-ocr-eng \
    tesseract-ocr-osd \
    fonts-noto-core \
    ghostscript \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app/backend

COPY web/backend/requirements.txt ./
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY web/backend/app ./app
COPY web/backend/config ./config
COPY web/backend/dictionaries ./dictionaries
COPY --from=frontend-builder /build/frontend/dist /app/frontend/dist

# Wire system Telugu tessdata & Noto Sans Telugu font so OCR and PDF export work out of the box
RUN TESS_DIR="$(find /usr/share/tesseract-ocr -name tel.traineddata -printf '%h\n' | head -n 1)" \
    && test -n "$TESS_DIR" \
    && rm -rf /app/backend/tessdata \
    && ln -s "$TESS_DIR" /app/backend/tessdata \
    && FONT_PATH="$(find /usr/share/fonts -name 'NotoSansTelugu-Regular.ttf' -o -iname '*telugu*.ttf' | head -n 1)" \
    && test -n "$FONT_PATH" \
    && ln -sfn "$FONT_PATH" /app/NotoSansTelugu-Regular.ttf

ENV TESSDATA_PREFIX=/app/backend/tessdata \
    CLEARDOC_TESSDATA_DIR=/app/backend/tessdata

EXPOSE 8000

CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
