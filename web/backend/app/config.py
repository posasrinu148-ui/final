"""Environment-based configuration for ClearDoc (multilingual platform, Telugu active first)."""

from __future__ import annotations

import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

BACKEND_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(BACKEND_ROOT / ".env", override=False)

SESSION_COOKIE_NAME = "cleardoc_session_id"


def _parse_bool(value: str | None, default: bool = False) -> bool:
    if value is None or value.strip() == "":
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_positive_int(value: str | None, default: int) -> int:
    if value is None or value.strip() == "":
        return default
    try:
        parsed = int(value.strip())
        return parsed if parsed > 0 else default
    except ValueError:
        return default


def _parse_origins(raw: str | None) -> tuple[str, ...]:
    if not raw or not raw.strip():
        return ("http://localhost:5173",)
    return tuple(origin.strip().rstrip("/") for origin in raw.split(",") if origin.strip())


def detect_telugu_font(configured_path: str) -> Path | None:
    if configured_path:
        p = Path(configured_path)
        if p.is_file():
            return p
    candidates = [
        Path(r"C:\Windows\Fonts\Nirmala.ttc"),
        Path(r"C:\Windows\Fonts\gautami.ttf"),
        Path("/usr/share/fonts/truetype/noto/NotoSansTelugu-Regular.ttf"),
        Path("/usr/share/fonts/truetype/lohit-telugu/Lohit-Telugu.ttf"),
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def detect_tesseract_binary(configured_cmd: str) -> str | None:
    if configured_cmd:
        p = Path(configured_cmd)
        if p.is_file():
            return str(p)
        found = shutil.which(configured_cmd)
        if found:
            return found
    found = shutil.which("tesseract")
    if found:
        return found
    candidates = [
        Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe"),
        Path(os.path.expandvars(r"%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe")),
    ]
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    return None


def detect_tessdata_dir(configured_dir: str, tesseract_bin: str | None) -> Path | None:
    """Find a directory containing `tel.traineddata` without renaming or altering it."""
    candidates: list[Path] = []
    if configured_dir:
        candidates.append(Path(configured_dir))
    env_prefix = (os.getenv("TESSDATA_PREFIX") or "").strip()
    if env_prefix:
        candidates.append(Path(env_prefix))
    # Local backend tessdata directory (e.g., verified copy of tel.traineddata)
    candidates.append(BACKEND_ROOT / "tessdata")
    if tesseract_bin:
        candidates.append(Path(tesseract_bin).parent / "tessdata")

    for candidate in candidates:
        if candidate.is_dir() and (candidate / "tel.traineddata").is_file():
            return candidate
    return None


@dataclass(frozen=True)
class Settings:
    env: str
    frontend_origins: tuple[str, ...]
    temp_dir: Path
    temp_ttl_minutes: int
    max_upload_bytes: int | None
    max_pages: int
    cookie_secure: bool
    screening_config_path: str
    logo_ref_dir: str
    tesseract_cmd: str
    tessdata_dir: str
    ocr_min_chars: int
    telugu_font_path: str

    @property
    def resolved_tesseract(self) -> str | None:
        return detect_tesseract_binary(self.tesseract_cmd)

    @property
    def resolved_tessdata_dir(self) -> Path | None:
        return detect_tessdata_dir(self.tessdata_dir, self.resolved_tesseract)

    @property
    def resolved_telugu_font(self) -> Path | None:
        return detect_telugu_font(self.telugu_font_path)


def get_settings() -> Settings:
    raw_temp = (os.getenv("CLEARDOC_TEMP_DIR") or "").strip()
    temp_dir = Path(raw_temp) if raw_temp else (Path(tempfile.gettempdir()) / "cleardoc_sessions")
    raw_max_mb = (os.getenv("CLEARDOC_MAX_UPLOAD_MB") or "").strip()
    max_upload_bytes: int | None = None
    if raw_max_mb:
        try:
            parsed_mb = int(raw_max_mb)
            if parsed_mb > 0:
                max_upload_bytes = parsed_mb * 1024 * 1024
        except ValueError:
            max_upload_bytes = None
    return Settings(
        env=(os.getenv("CLEARDOC_ENV") or "development").strip().lower(),
        frontend_origins=_parse_origins(os.getenv("CLEARDOC_FRONTEND_ORIGIN")),
        temp_dir=temp_dir,
        temp_ttl_minutes=_parse_positive_int(os.getenv("CLEARDOC_TEMP_TTL_MINUTES"), 30),
        max_upload_bytes=max_upload_bytes,
        max_pages=_parse_positive_int(os.getenv("CLEARDOC_MAX_PAGES"), 50),
        cookie_secure=_parse_bool(os.getenv("CLEARDOC_COOKIE_SECURE"), default=False),
        screening_config_path=(os.getenv("CLEARDOC_SCREENING_CONFIG_PATH") or "").strip(),
        logo_ref_dir=(os.getenv("CLEARDOC_LOGO_REF_DIR") or "").strip(),
        tesseract_cmd=(os.getenv("CLEARDOC_TESSERACT_CMD") or "").strip(),
        tessdata_dir=(os.getenv("CLEARDOC_TESSDATA_DIR") or "").strip(),
        ocr_min_chars=_parse_positive_int(os.getenv("CLEARDOC_OCR_MIN_CHARS"), 25),
        telugu_font_path=(os.getenv("CLEARDOC_TELUGU_FONT_PATH") or "").strip(),
    )
