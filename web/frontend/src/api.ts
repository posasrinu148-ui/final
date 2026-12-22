const RAW_BASE = (import.meta.env.VITE_API_BASE_URL as string | undefined)?.trim() ?? '';
const API_BASE = RAW_BASE.replace(/\/+$/, '');

export function apiUrl(path: string): string {
  const normalized = path.startsWith('/') ? path : `/${path}`;
  return `${API_BASE}${normalized}`;
}

export interface EngineCapability {
  available: boolean;
  engine: string;
  message: string;
}

export interface HealthResponse {
  status: string;
  service: string;
  language_scope: string;
  language_name: string;
  auth_required: boolean;
  storage_mode: string;
  database_required: boolean;
  temp_ttl_minutes: number;
  max_upload_mb: number | null;
  timestamp: string;
  capabilities: {
    ocr: {
      available: boolean;
      ocrmypdf_available: boolean;
      ocrmypdf_version: string | null;
      binary_found: boolean;
      tesseract_version: string | null;
      telugu_lang_pack: boolean;
      tessdata_dir_ready: boolean;
      language_code: string;
      low_confidence_threshold: number;
      reason: string;
    };
    screening: {
      reference_mode: string;
      config_name: string;
      logo_references_configured: boolean;
      authenticity_verification: boolean;
    };
    proofreading_engines: Record<string, EngineCapability>;
    exports: {
      txt: { available: boolean; label: string };
      pdf: {
        available: boolean;
        label: string;
        font_configured: string | null;
        reason: string | null;
      };
    };
    ml_connected: boolean;
  };
}

export interface ScreeningCheck {
  id: string;
  label: string;
  category: 'text' | 'visual';
  status: 'passed' | 'not_found' | 'unavailable';
  matched: boolean;
  score: number | null;
  explanation: string;
}

export interface ScreeningResult {
  status: 'accepted' | 'rejected' | 'uncertain';
  label: string;
  reference_mode: string;
  config_name: string;
  authenticity_verified: boolean;
  user_message: string;
  next_action: 'proceed' | 'retry_or_request_review' | 'stop';
  confidence: number | null;
  disclaimer: string;
  diagnostics: {
    checks: ScreeningCheck[];
    observed_check_count: number;
    passed_check_count: number;
    has_readable_text: boolean;
  };
}

export interface LanguageResult {
  language_code: string | null;
  language_name: string | null;
  detected_languages?: string[];
  page_languages?: Record<string, string>;
  confidence: number | null;
  source: string | null;
  needs_review: boolean;
  supported: boolean;
  message: string;
  script_stats?: {
    telugu_chars: number;
    other_indic_chars: number;
    latin_letters: number;
  };
}

export interface BoundingBoxRect {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
}

export interface SuggestionItem {
  id: string;
  document_id: string;
  page_number: number;
  issue_type: 'spelling' | 'grammar' | 'punctuation' | 'terminology' | 'formatting';
  original_text: string;
  proposed_correction: string;
  final_text: string | null;
  explanation: string;
  confidence: number | null;
  language_code: string;
  start_offset: number;
  end_offset: number;
  bounding_boxes: {
    v: number;
    page: number;
    unit: string;
    origin: string;
    rects: BoundingBoxRect[];
  } | null;
  decision: 'pending' | 'accepted' | 'edited' | 'dismissed';
  reviewed_at: string | null;
  source_engine: string;
}

export interface DocumentSummary {
  id: string;
  original_filename: string;
  file_size_bytes: number;
  page_count: number;
  processing_status: string;
  screening: ScreeningResult;
  language: LanguageResult;
  ocr_status: {
    available: boolean;
    reason: string;
  };
  ocr_pdf_available: boolean;
  ocr_pdf_url: string | null;
  ocr_review_required: boolean;
  ocr_confirmed: boolean;
  ocr_confirmed_at: string | null;
  proofreading_engines: Record<string, EngineCapability>;
  human_review_requested: boolean;
  human_review_requested_at: string | null;
  total_suggestions: number;
  pending_by_type: Record<string, number>;
  pages: Array<{
    page_number: number;
    extraction_method: string;
    ocr_language: string | null;
    ocr_confidence: number | null;
    needs_review: boolean;
    processing_status: string;
    suggestion_count: number;
    ocr_note: string | null;
  }>;
  expires_at: string | null;
  temporary_only: boolean;
}

export interface WordBox {
  text: string;
  confidence: number | null;
  x0: number;
  y0: number;
  x1: number;
  y1: number;
}

export interface PageDetail {
  document_id: string;
  page_number: number;
  page_count: number;
  extracted_text: string;
  reviewed_text: string;
  extraction_method: string;
  ocr_language: string | null;
  ocr_confidence: number | null;
  needs_review: boolean;
  ocr_note: string | null;
  width_pt: number;
  height_pt: number;
  rotation: number;
  processing_status: string;
  image_url: string;
  words: WordBox[];
  suggestions: SuggestionItem[];
}

async function safeJson<T>(res: Response): Promise<T | null> {
  try {
    return (await res.json()) as T;
  } catch {
    return null;
  }
}

export async function fetchHealth(): Promise<
  { ok: true; data: HealthResponse } | { ok: false; message: string }
> {
  try {
    const res = await fetch(apiUrl('/api/health'), { credentials: 'include' });
    const data = await safeJson<HealthResponse>(res);
    if (!res.ok || !data) {
      return { ok: false, message: `Backend returned HTTP ${res.status}.` };
    }
    return { ok: true, data };
  } catch {
    return {
      ok: false,
      message: 'Cannot reach the ClearDoc backend. Ensure FastAPI is running on port 8000.',
    };
  }
}

export async function uploadPdf(
  file: File,
): Promise<{ ok: true; data: DocumentSummary } | { ok: false; message: string }> {
  const form = new FormData();
  form.append('file', file);
  try {
    const res = await fetch(apiUrl('/api/documents'), {
      method: 'POST',
      credentials: 'include',
      body: form,
    });
    const data = await safeJson<DocumentSummary & { detail?: { message?: string } }>(res);
    if (!res.ok || !data) {
      return {
        ok: false,
        message: data?.detail?.message ?? `Upload failed (HTTP ${res.status}).`,
      };
    }
    return { ok: true, data };
  } catch {
    return {
      ok: false,
      message: 'Network error while uploading PDF. Check that the backend is running.',
    };
  }
}

export async function fetchPage(
  docId: string,
  pageNumber: number,
): Promise<{ ok: true; data: PageDetail } | { ok: false; message: string }> {
  try {
    const res = await fetch(apiUrl(`/api/documents/${docId}/pages/${pageNumber}`), {
      credentials: 'include',
    });
    const data = await safeJson<PageDetail & { detail?: { message?: string } }>(res);
    if (!res.ok || !data) {
      return { ok: false, message: data?.detail?.message ?? `Failed to load page ${pageNumber}.` };
    }
    return { ok: true, data };
  } catch {
    return { ok: false, message: 'Network error while loading page.' };
  }
}

export async function submitSuggestionDecision(
  docId: string,
  suggestionId: string,
  action: 'accept' | 'edit' | 'dismiss',
  newText?: string,
): Promise<
  | { ok: true; suggestion: SuggestionItem; reviewedText: string }
  | { ok: false; message: string }
> {
  const requestId =
    typeof crypto !== 'undefined' && 'randomUUID' in crypto
      ? crypto.randomUUID()
      : `${Date.now()}-${Math.random().toString(36).slice(2, 10)}`;
  try {
    const res = await fetch(
      apiUrl(`/api/documents/${docId}/suggestions/${suggestionId}`),
      {
        method: 'PATCH',
        credentials: 'include',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          action,
          new_text: action === 'edit' ? newText ?? '' : null,
          request_id: requestId,
        }),
      },
    );
    const data = await safeJson<{
      suggestion?: SuggestionItem;
      reviewed_text?: string;
      detail?: { message?: string };
    }>(res);
    if (!res.ok || !data?.suggestion) {
      return { ok: false, message: data?.detail?.message ?? `Update failed (HTTP ${res.status}).` };
    }
    return {
      ok: true,
      suggestion: data.suggestion,
      reviewedText: data.reviewed_text ?? '',
    };
  } catch {
    return { ok: false, message: 'Network error while saving decision.' };
  }
}

export async function requestHumanReview(
  docId: string,
): Promise<{ ok: true; message: string } | { ok: false; message: string }> {
  try {
    const res = await fetch(apiUrl(`/api/documents/${docId}/request-review`), {
      method: 'POST',
      credentials: 'include',
    });
    const data = await safeJson<{ message?: string; detail?: { message?: string } }>(res);
    if (!res.ok) {
      return { ok: false, message: data?.detail?.message ?? `Request failed (HTTP ${res.status}).` };
    }
    return { ok: true, message: data?.message ?? 'Human review requested for this session.' };
  } catch {
    return { ok: false, message: 'Network error while submitting review request.' };
  }
}

export async function createExport(
  docId: string,
  format: 'txt' | 'pdf',
): Promise<
  | { ok: true; downloadUrl: string; filename: string }
  | { ok: false; message: string }
> {
  try {
    const res = await fetch(apiUrl(`/api/documents/${docId}/exports`), {
      method: 'POST',
      credentials: 'include',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ format }),
    });
    const data = await safeJson<{
      download_url?: string;
      filename?: string;
      detail?: { message?: string };
    }>(res);
    if (!res.ok || !data?.download_url) {
      return { ok: false, message: data?.detail?.message ?? `Export failed (HTTP ${res.status}).` };
    }
    return {
      ok: true,
      downloadUrl: apiUrl(data.download_url),
      filename: data.filename ?? `reviewed.${format}`,
    };
  } catch {
    return { ok: false, message: 'Network error while preparing export.' };
  }
}

export async function deleteDocument(docId: string): Promise<boolean> {
  try {
    const res = await fetch(apiUrl(`/api/documents/${docId}`), {
      method: 'DELETE',
      credentials: 'include',
    });
    return res.ok;
  } catch {
    return false;
  }
}

export async function confirmOcr(
  docId: string,
): Promise<{ ok: true; data: DocumentSummary } | { ok: false; message: string }> {
  try {
    const res = await fetch(apiUrl(`/api/documents/${docId}/confirm-ocr`), {
      method: 'POST',
      credentials: 'include',
    });
    const data = await safeJson<DocumentSummary & { detail?: { message?: string } }>(res);
    if (!res.ok || !data) {
      return {
        ok: false,
        message: data?.detail?.message ?? `Could not confirm OCR (HTTP ${res.status}).`,
      };
    }
    return { ok: true, data };
  } catch {
    return { ok: false, message: 'Network error while confirming OCR text.' };
  }
}

export async function clearTemporarySession(): Promise<boolean> {
  try {
    const res = await fetch(apiUrl('/api/session'), {
      method: 'DELETE',
      credentials: 'include',
    });
    return res.ok;
  } catch {
    return false;
  }
}
