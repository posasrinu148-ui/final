"""Backend OCR service powered by OCRmyPDF + Tesseract (`tel`).

Design invariants:
- Never modifies the original uploaded PDF (`source.pdf`).
- Stores the OCR-enhanced searchable PDF strictly as a temporary artifact inside the
  per-session directory (`ocr_searchable.pdf`).
- Uses `TESSDATA_PREFIX` pointing to the verified directory containing `tel.traineddata`
  without renaming or altering the trained-data file.
- Computes normalized (0..1) top-left word bounding boxes and scales Tesseract's
  0..100 confidence scores to 0..1.
- Fails honestly with clear diagnostics if Tesseract or `tel.traineddata` is missing;
  never fabricates OCR output.
"""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from app.config import Settings

LOW_OCR_CONFIDENCE_THRESHOLD = 0.70
OCR_LANGUAGE_CODE = "tel"


@dataclass(frozen=True)
class OcrCapability:
    available: bool
    ocrmypdf_available: bool
    ocrmypdf_version: str | None
    binary_found: bool
    tesseract_version: str | None
    telugu_lang_pack: bool
    english_lang_pack: bool
    available_languages: tuple[str, ...]
    tessdata_dir_ready: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "ocrmypdf_available": self.ocrmypdf_available,
            "ocrmypdf_version": self.ocrmypdf_version,
            "binary_found": self.binary_found,
            "tesseract_version": self.tesseract_version,
            "telugu_lang_pack": self.telugu_lang_pack,
            "english_lang_pack": self.english_lang_pack,
            "available_languages": list(self.available_languages),
            "tessdata_dir_ready": self.tessdata_dir_ready,
            "language_code": "+".join(self.available_languages) if self.available_languages else OCR_LANGUAGE_CODE,
            "low_confidence_threshold": LOW_OCR_CONFIDENCE_THRESHOLD,
            "reason": self.reason,
        }


def _ocr_env(settings: Settings) -> dict[str, str]:
    env = os.environ.copy()
    tess_dir = settings.resolved_tessdata_dir
    if tess_dir is not None:
        env["TESSDATA_PREFIX"] = str(tess_dir)
    tess_bin = settings.resolved_tesseract
    if tess_bin:
        bin_dir = str(Path(tess_bin).parent)
        existing_path = env.get("PATH", "")
        if bin_dir.lower() not in existing_path.lower():
            env["PATH"] = f"{bin_dir}{os.pathsep}{existing_path}"
    return env


def _check_ocrmypdf() -> tuple[bool, str | None]:
    try:
        import ocrmypdf  # type: ignore[import-not-found]

        return True, getattr(ocrmypdf, "__version__", None)
    except Exception:
        return False, None


def check_ocr_capability(settings: Settings) -> OcrCapability:
    ocrmypdf_ok, ocrmypdf_ver = _check_ocrmypdf()
    binary = settings.resolved_tesseract
    tess_dir = settings.resolved_tessdata_dir
    tess_dir_ready = tess_dir is not None

    if not ocrmypdf_ok:
        return OcrCapability(
            available=False,
            ocrmypdf_available=False,
            ocrmypdf_version=None,
            binary_found=binary is not None,
            tesseract_version=None,
            telugu_lang_pack=tess_dir_ready,
            english_lang_pack=False,
            available_languages=(),
            tessdata_dir_ready=tess_dir_ready,
            reason="OCRmyPDF Python package is not installed in the backend environment.",
        )

    if not binary:
        return OcrCapability(
            available=False,
            ocrmypdf_available=True,
            ocrmypdf_version=ocrmypdf_ver,
            binary_found=False,
            tesseract_version=None,
            telugu_lang_pack=tess_dir_ready,
            english_lang_pack=False,
            available_languages=(),
            tessdata_dir_ready=tess_dir_ready,
            reason=(
                "OCRmyPDF is installed and tel.traineddata is "
                + ("ready" if tess_dir_ready else "missing")
                + ", but the Tesseract executable is not installed on this server. "
                "Install Tesseract 64-bit (e.g., `winget install -e --id tesseract-ocr.tesseract`) "
                "or set CLEARDOC_TESSERACT_CMD."
            ),
        )

    env = _ocr_env(settings)
    try:
        ver_proc = subprocess.run(
            [binary, "--version"],
            capture_output=True,
            text=True,
            timeout=5,
            env=env,
            check=False,
        )
        first_line = (ver_proc.stdout or ver_proc.stderr).splitlines()[:1]
        tess_ver = first_line[0].strip() if first_line else None
    except OSError:
        return OcrCapability(
            available=False,
            ocrmypdf_available=True,
            ocrmypdf_version=ocrmypdf_ver,
            binary_found=False,
            tesseract_version=None,
            telugu_lang_pack=tess_dir_ready,
            english_lang_pack=False,
            available_languages=(),
            tessdata_dir_ready=tess_dir_ready,
            reason="Tesseract executable was found but could not be executed.",
        )

    try:
        lang_proc = subprocess.run(
            [binary, "--list-langs"],
            capture_output=True,
            text=True,
            timeout=5,
            env=env,
            check=False,
        )
        langs = {
            line.strip()
            for line in (lang_proc.stdout + "\n" + lang_proc.stderr).splitlines()
            if line.strip() and not line.lower().startswith("list of available languages")
        }
    except OSError:
        langs = set()

    has_tel = OCR_LANGUAGE_CODE in langs
    has_eng = "eng" in langs
    enabled_langs = tuple(l for l in ("tel", "eng") if l in langs)
    if not has_tel:
        return OcrCapability(
            available=False,
            ocrmypdf_available=True,
            ocrmypdf_version=ocrmypdf_ver,
            binary_found=True,
            tesseract_version=tess_ver,
            telugu_lang_pack=False,
            english_lang_pack=has_eng,
            available_languages=enabled_langs,
            tessdata_dir_ready=tess_dir_ready,
            reason=(
                "Tesseract is installed, but Telugu ('tel') traineddata could not be loaded. "
                "Place tel.traineddata in TESSDATA_PREFIX or CLEARDOC_TESSDATA_DIR."
            ),
        )

    return OcrCapability(
        available=True,
        ocrmypdf_available=True,
        ocrmypdf_version=ocrmypdf_ver,
        binary_found=True,
        tesseract_version=tess_ver,
        telugu_lang_pack=True,
        english_lang_pack=has_eng,
        available_languages=enabled_langs,
        tessdata_dir_ready=True,
        reason=(
            f"OCRmyPDF + Tesseract OCR ready ({'+'.join(enabled_langs)})."
        ),
    )


def run_ocrmypdf_searchable(
    source_pdf_path: Path,
    output_pdf_path: Path,
    settings: Settings,
    force_ocr: bool = False,
    languages: tuple[str, ...] = (OCR_LANGUAGE_CODE,),
) -> tuple[bool, str | None]:
    """Add a searchable OCR text layer to scanned pages without modifying source_pdf_path."""
    binary = settings.resolved_tesseract
    if not binary:
        return False, "Tesseract executable not available."

    env = _ocr_env(settings)
    # Apply temporary env variables cleanly for the OCRmyPDF call inside this process
    old_tessdata = os.environ.get("TESSDATA_PREFIX")
    old_path = os.environ.get("PATH")
    try:
        if "TESSDATA_PREFIX" in env:
            os.environ["TESSDATA_PREFIX"] = env["TESSDATA_PREFIX"]
        os.environ["PATH"] = env["PATH"]

        import ocrmypdf  # type: ignore[import-not-found]

        ocrmypdf.ocr(
            input_file_or_options=str(source_pdf_path),
            output_file=str(output_pdf_path),
            language=list(languages) if languages else [OCR_LANGUAGE_CODE],
            skip_text=not force_ocr,  # Keep clean selectable text untouched unless font map is corrupted
            force_ocr=force_ocr,  # Re-OCR pages with corrupted CIDFont/mojibake ToUnicode layers
            output_type="pdf",  # Avoid mandatory Ghostscript dependency for PDF/A conversion
            tesseract_oem=1,  # LSTM engine (compatible with Telugu LSTM traineddata)
            jobs=1,
            use_threads=True,  # Avoid Windows multiprocessing spawn issues inside FastAPI
            progress_bar=False,
        )
        return output_pdf_path.is_file(), None
    except Exception as exc:
        # Never leak raw user file paths or document contents in error messages
        return False, f"OCRmyPDF failed ({type(exc).__name__})."
    finally:
        if old_tessdata is None:
            os.environ.pop("TESSDATA_PREFIX", None)
        else:
            os.environ["TESSDATA_PREFIX"] = old_tessdata
        if old_path is not None:
            os.environ["PATH"] = old_path


def run_tesseract_tsv_on_image(
    image_path: Path,
    settings: Settings,
    language: str = OCR_LANGUAGE_CODE,
) -> tuple[str, float | None, list[dict[str, Any]]]:
    """Extract text, confidence (0..1), and normalized (0..1) word bounding boxes."""
    binary = settings.resolved_tesseract
    if not binary:
        return "", None, []

    env = _ocr_env(settings)
    cmd = [
        binary,
        str(image_path),
        "stdout",
        "-l",
        language,
        "--oem",
        "1",
    ]
    tess_dir = settings.resolved_tessdata_dir
    if tess_dir is not None:
        # Use --tessdata-dir so Tesseract still finds its own built-in configs/tsv file
        cmd.extend(["--tessdata-dir", str(tess_dir)])
        env.pop("TESSDATA_PREFIX", None)
    cmd.extend(["-c", "tessedit_create_tsv=1"])
    cmd.append("tsv")
    # If tessdata_dir lacks configs/tsv, fall back to built-in config via env + tessedit_create_tsv
    proc = subprocess.run(
        cmd[:-1] if (tess_dir is not None and not (tess_dir / "configs" / "tsv").is_file()) else cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=45,
        env=env,
        check=False,
    )
    if proc.returncode != 0:
        return "", None, []

    with Image.open(image_path) as img:
        img_w, img_h = img.size

    lines_map: dict[tuple[int, int, int], list[str]] = {}
    words_out: list[dict[str, Any]] = []
    confs: list[float] = []

    rows = proc.stdout.splitlines()
    for row in rows[1:]:
        cols = row.split("\t")
        if len(cols) < 12:
            continue
        text = cols[11]
        if not text.strip():
            continue
        try:
            block = int(cols[2])
            par = int(cols[3])
            line_num = int(cols[4])
            left = float(cols[6])
            top = float(cols[7])
            width = float(cols[8])
            height = float(cols[9])
            conf = float(cols[10])
        except ValueError:
            continue

        if conf >= 0:
            confs.append(conf / 100.0)
        lines_map.setdefault((block, par, line_num), []).append(text)
        if img_w > 0 and img_h > 0:
            words_out.append(
                {
                    "text": text,
                    "confidence": round(conf / 100.0, 4) if conf >= 0 else None,
                    "x0": round(max(0.0, min(1.0, left / img_w)), 4),
                    "y0": round(max(0.0, min(1.0, top / img_h)), 4),
                    "x1": round(max(0.0, min(1.0, (left + width) / img_w)), 4),
                    "y1": round(max(0.0, min(1.0, (top + height) / img_h)), 4),
                }
            )

    assembled = "\n".join(" ".join(parts) for _, parts in sorted(lines_map.items()))
    avg_conf = round(sum(confs) / len(confs), 4) if confs else None
    return assembled, avg_conf, words_out


def run_best_language_ocr_on_image(
    image_path: Path,
    settings: Settings,
    available_languages: tuple[str, ...],
) -> tuple[str, float | None, list[dict[str, Any]], str]:
    """Run available OCR models (`tel`, `eng`) per page and pick the higher-confidence result.

    Avoids garbling English pages through a Telugu-only OCR model (or Telugu pages through
    an English-only model) on bilingual government PDFs.
    """
    candidates = available_languages or (OCR_LANGUAGE_CODE,)
    best_lang = candidates[0]
    best_text = ""
    best_conf: float | None = None
    best_words: list[dict[str, Any]] = []
    best_score = -1.0

    for lang in candidates:
        text, conf, words = run_tesseract_tsv_on_image(image_path, settings, language=lang)
        if not text.strip():
            continue
        score = conf if conf is not None else 0.0
        if score > best_score:
            best_score = score
            best_lang = lang
            best_text = text
            best_conf = conf
            best_words = words

    return best_text, best_conf, best_words, best_lang
