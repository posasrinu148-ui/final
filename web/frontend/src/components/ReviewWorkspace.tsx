import { useCallback, useEffect, useMemo, useState } from 'react';
import {
  apiUrl,
  confirmOcr,
  createExport,
  fetchPage,
  submitSuggestionDecision,
  type DocumentSummary,
  type PageDetail,
  type SuggestionItem,
} from '../api';

function renderHighlightedCodePoints(
  text: string,
  suggestions: SuggestionItem[],
  activeId: string | null,
  onSelect: (id: string) => void,
) {
  const cps = Array.from(text);
  const sorted = [...suggestions].sort((a, b) => a.start_offset - b.start_offset);
  const parts: JSX.Element[] = [];
  let cursor = 0;

  for (const s of sorted) {
    if (s.start_offset < cursor || s.end_offset > cps.length) continue;
    if (s.start_offset > cursor) {
      parts.push(<span key={`t-${cursor}`}>{cps.slice(cursor, s.start_offset).join('')}</span>);
    }
    const slice = cps.slice(s.start_offset, s.end_offset).join('');
    const display = s.decision === 'accepted' || s.decision === 'edited'
      ? (s.final_text ?? '')
      : slice;
    const isActive = s.id === activeId;
    const colorCls =
      s.decision === 'accepted' || s.decision === 'edited'
        ? 'bg-light-secondary-container text-light-on-secondary-container dark:bg-dark-secondary-container dark:text-dark-on-secondary-container'
        : s.decision === 'dismissed'
          ? 'bg-light-surface-container text-light-on-surface-variant line-through'
          : 'bg-light-error-container text-light-on-error-container underline decoration-light-error';
    const ringCls = isActive ? 'ring-2 ring-light-primary' : '';
    const label = display === '' ? '∅' : display.replace(/ /g, '·');

    parts.push(
      <mark
        key={`s-${s.id}`}
        role="button"
        tabIndex={0}
        onClick={() => onSelect(s.id)}
        onKeyDown={(e) => {
          if (e.key === 'Enter' || e.key === ' ') onSelect(s.id);
        }}
        title={`${s.issue_type}: ${s.explanation}`}
        className={`cursor-pointer rounded-sm px-0.5 whitespace-pre-wrap ${colorCls} ${ringCls}`}
      >
        {label}
      </mark>,
    );
    cursor = s.end_offset;
  }

  if (cursor < cps.length) {
    parts.push(<span key={`t-end`}>{cps.slice(cursor).join('')}</span>);
  }
  return parts;
}

export function ReviewWorkspace({
  documentSummary,
  pdfExportAvailable,
  pdfExportReason,
  onDocumentUpdated,
  onClearSession,
}: {
  documentSummary: DocumentSummary;
  pdfExportAvailable: boolean;
  pdfExportReason: string | null;
  onDocumentUpdated: (doc: DocumentSummary) => void;
  onClearSession: () => void;
}) {
  const [pageNumber, setPageNumber] = useState(1);
  const [page, setPage] = useState<PageDetail | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [activeId, setActiveId] = useState<string | null>(null);
  const [viewMode, setViewMode] = useState<'annotated' | 'reviewed'>('annotated');
  const [showWordBoxes, setShowWordBoxes] = useState(false);
  const [confirmingOcr, setConfirmingOcr] = useState(false);
  const [editDraft, setEditDraft] = useState<string>('');
  const [editing, setEditing] = useState(false);
  const [actionMsg, setActionMsg] = useState<string | null>(null);
  const [exportFormat, setExportFormat] = useState<'txt' | 'pdf'>('txt');
  const [deleteAfterExport, setDeleteAfterExport] = useState(false);
  const [exportBusy, setExportBusy] = useState(false);

  // Check browser Speech Synthesis Telugu voice availability honestly
  const [teluguVoiceAvailable, setTeluguVoiceAvailable] = useState<boolean | null>(null);
  const [speaking, setSpeaking] = useState(false);

  useEffect(() => {
    if (typeof window === 'undefined' || !('speechSynthesis' in window)) {
      setTeluguVoiceAvailable(false);
      return;
    }
    const checkVoices = () => {
      const voices = window.speechSynthesis.getVoices();
      const found = voices.some((v) => v.lang.toLowerCase().startsWith('te'));
      setTeluguVoiceAvailable(found);
    };
    checkVoices();
    window.speechSynthesis.onvoiceschanged = checkVoices;
    return () => {
      window.speechSynthesis.cancel();
      window.speechSynthesis.onvoiceschanged = null;
    };
  }, []);

  const loadPage = useCallback(async (pnum: number) => {
    setLoading(true);
    setError(null);
    setEditing(false);
    const res = await fetchPage(documentSummary.id, pnum);
    setLoading(false);
    if (!res.ok) {
      setError(res.message);
      setPage(null);
      return;
    }
    setPage(res.data);
    setActiveId(res.data.suggestions[0]?.id ?? null);
  }, [documentSummary.id]);

  useEffect(() => {
    void loadPage(pageNumber);
  }, [loadPage, pageNumber]);

  const activeSuggestion = useMemo(
    () => page?.suggestions.find((s) => s.id === activeId) ?? null,
    [page, activeId],
  );

  const pendingCount = useMemo(
    () => page?.suggestions.filter((s) => s.decision === 'pending').length ?? 0,
    [page],
  );

  const wordCount = useMemo(() => {
    if (!page?.extracted_text.trim()) return 0;
    return page.extracted_text.trim().split(/\s+/).length;
  }, [page]);

  const handleDecision = async (action: 'accept' | 'edit' | 'dismiss', customText?: string) => {
    if (!page || !activeSuggestion) return;
    setActionMsg(null);
    const res = await submitSuggestionDecision(
      documentSummary.id,
      activeSuggestion.id,
      action,
      customText,
    );
    if (!res.ok) {
      setActionMsg(res.message);
      return;
    }
    setEditing(false);
    setPage({
      ...page,
      reviewed_text: res.reviewedText,
      suggestions: page.suggestions.map((s) =>
        s.id === res.suggestion.id ? res.suggestion : s,
      ),
    });
    setActionMsg(
      action === 'accept'
        ? 'Suggestion accepted.'
        : action === 'edit'
          ? 'Custom edit applied.'
          : 'Suggestion dismissed.',
    );
  };

  const handleConfirmOcr = async () => {
    setConfirmingOcr(true);
    setActionMsg(null);
    const res = await confirmOcr(documentSummary.id);
    setConfirmingOcr(false);
    if (!res.ok) {
      setActionMsg(res.message);
      return;
    }
    onDocumentUpdated(res.data);
    await loadPage(pageNumber);
    setActionMsg('OCR text confirmed. Available checks have been updated.');
  };

  const handleExport = async () => {
    setExportBusy(true);
    setActionMsg(null);
    const res = await createExport(documentSummary.id, exportFormat);
    setExportBusy(false);
    if (!res.ok) {
      setActionMsg(res.message);
      return;
    }
    const url = deleteAfterExport ? `${res.downloadUrl}?delete_after=true` : res.downloadUrl;
    const link = document.createElement('a');
    link.href = url;
    link.download = res.filename;
    document.body.appendChild(link);
    link.click();
    link.remove();

    if (deleteAfterExport) {
      onClearSession();
    } else {
      setActionMsg(`Exported ${res.filename}. Temporary files remain until session clear or expiry.`);
    }
  };

  const handleReadAloud = () => {
    if (!page || !teluguVoiceAvailable || !('speechSynthesis' in window)) return;
    if (speaking) {
      window.speechSynthesis.cancel();
      setSpeaking(false);
      return;
    }
    const text = page.reviewed_text || page.extracted_text;
    const utter = new SpeechSynthesisUtterance(text);
    const teVoice = window.speechSynthesis
      .getVoices()
      .find((v) => v.lang.toLowerCase().startsWith('te'));
    if (teVoice) utter.voice = teVoice;
    utter.lang = teVoice?.lang ?? 'te-IN';
    utter.onend = () => setSpeaking(false);
    utter.onerror = () => setSpeaking(false);
    setSpeaking(true);
    window.speechSynthesis.speak(utter);
  };

  const rects = activeSuggestion?.bounding_boxes?.rects ?? [];

  return (
    <div className="w-full max-w-7xl mx-auto flex flex-col gap-gutter-lg">
      {/* Top Status & Screening Estimate Banner */}
      <section className="rounded-lg bg-light-surface-container-lowest dark:bg-dark-surface-container-low border border-light-outline-variant dark:border-dark-outline-variant p-gutter-md flex flex-wrap items-center justify-between gap-gutter-md">
        <div className="flex flex-wrap items-center gap-gutter-sm">
          <span className="px-2.5 py-1 rounded bg-light-secondary-container text-light-on-secondary-container font-label text-label-sm">
            {documentSummary.screening.label}
          </span>
          <span className="font-title text-title-md text-light-on-surface dark:text-dark-on-surface">
            {documentSummary.original_filename}
          </span>
          <span className="px-2 py-0.5 rounded bg-light-surface-container dark:bg-dark-surface-container font-label text-label-sm text-light-on-surface-variant dark:text-dark-on-surface-variant tabular-nums">
            {pendingCount} pending · {wordCount} words
          </span>
          {documentSummary.language.supported && documentSummary.language.language_name ? (
            <span className="px-2 py-0.5 rounded bg-light-secondary-container/70 text-light-on-secondary-container font-label text-label-sm">
              {documentSummary.language.language_name}{' '}
              {documentSummary.language.confidence !== null
                ? `${Math.round(documentSummary.language.confidence * 100)}%`
                : ''}
            </span>
          ) : (
            <span className="px-2 py-0.5 rounded bg-light-error-container text-light-on-error-container font-label text-label-sm">
              {documentSummary.language.message}
            </span>
          )}
        </div>

        {/* Export Controls */}
        <div className="flex flex-wrap items-center gap-gutter-sm">
          <select
            aria-label="Export format"
            value={exportFormat}
            onChange={(e) => setExportFormat(e.target.value as 'txt' | 'pdf')}
            className="px-gutter-sm py-2 rounded border border-light-outline-variant dark:border-dark-outline-variant bg-light-surface-container-lowest dark:bg-dark-surface-container text-light-on-surface dark:text-dark-on-surface font-label text-label-sm"
          >
            <option value="txt">UTF-8 .txt</option>
            <option value="pdf" disabled={!pdfExportAvailable}>
              PDF .pdf {!pdfExportAvailable ? '(font unavailable)' : ''}
            </option>
          </select>

          <label className="inline-flex items-center gap-1.5 font-body text-body-sm text-light-on-surface-variant dark:text-dark-on-surface-variant">
            <input
              type="checkbox"
              checked={deleteAfterExport}
              onChange={(e) => setDeleteAfterExport(e.target.checked)}
            />
            <span>Delete after download</span>
          </label>

          <button
            type="button"
            disabled={
              exportBusy ||
              !documentSummary.language.supported ||
              (documentSummary.ocr_review_required && !documentSummary.ocr_confirmed)
            }
            onClick={() => void handleExport()}
            className="inline-flex items-center gap-gutter-xs px-gutter-lg py-2 rounded bg-light-primary text-light-on-primary font-label text-label-md hover:bg-light-secondary disabled:opacity-50 transition-colors"
          >
            <span className="material-symbols-outlined text-title-md" aria-hidden="true">
              download
            </span>
            <span>{exportBusy ? 'Preparing...' : 'Export'}</span>
          </button>
        </div>
      </section>

      {/* OCR Inspection Gate (holds proofreading until reviewer confirms scanned OCR) */}
      {documentSummary.ocr_review_required && !documentSummary.ocr_confirmed && (
        <section
          role="alert"
          className="rounded-lg border border-light-tertiary bg-light-tertiary-container/75 text-light-on-tertiary-container p-gutter-md flex flex-wrap items-center justify-between gap-gutter-md"
        >
          <div className="flex flex-col gap-0.5 max-w-3xl">
            <h2 className="font-title text-title-md">
              Inspect OCR text before proofreading
            </h2>
            <p className="font-body text-body-sm">
              One or more scanned pages were processed with OCRmyPDF + Tesseract (Telugu{' '}
              <code className="font-mono">tel</code>). Compare the recognized text and word boxes
              against the scanned page image first — uncertain OCR output is never treated as a
              confirmed spelling or grammar error.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-gutter-xs">
            {documentSummary.ocr_pdf_available && documentSummary.ocr_pdf_url && (
              <a
                href={apiUrl(documentSummary.ocr_pdf_url)}
                download
                className="inline-flex items-center gap-1 px-gutter-md py-2 rounded border border-light-outline bg-light-surface-container-lowest text-light-on-surface font-label text-label-sm hover:bg-light-surface-container-low"
              >
                <span className="material-symbols-outlined text-title-md" aria-hidden="true">
                  download
                </span>
                <span>Temporary OCR PDF</span>
              </a>
            )}
            <button
              type="button"
              disabled={confirmingOcr}
              onClick={() => void handleConfirmOcr()}
              className="px-gutter-lg py-2 rounded bg-light-primary text-light-on-primary font-label text-label-md hover:bg-light-secondary disabled:opacity-60"
            >
              {confirmingOcr ? 'Confirming...' : 'Confirm OCR text & continue'}
            </button>
          </div>
        </section>
      )}

      {documentSummary.ocr_pdf_available &&
        documentSummary.ocr_pdf_url &&
        documentSummary.ocr_confirmed && (
          <div className="flex flex-wrap items-center justify-between gap-2 px-gutter-md py-2 rounded border border-light-outline-variant bg-light-surface-container-low dark:bg-dark-surface-container font-body text-body-sm">
            <span>
              Original PDF is unchanged. A temporary searchable OCR PDF artifact is available for
              this session.
            </span>
            <a
              href={apiUrl(documentSummary.ocr_pdf_url)}
              download
              className="underline font-label text-label-sm text-light-primary dark:text-dark-secondary"
            >
              Download temporary OCR PDF
            </a>
          </div>
        )}

      {/* Honest Notices: screening estimate + ML spelling/grammar unavailable */}
      <section className="rounded border border-light-outline-variant dark:border-dark-outline-variant bg-light-surface-container-low dark:bg-dark-surface-container px-gutter-md py-gutter-sm flex flex-col gap-1 font-body text-body-sm text-light-on-surface-variant dark:text-dark-on-surface-variant">
        <p>
          <strong>Format screening notice:</strong> {documentSummary.screening.disclaimer}
        </p>
        <p>
          <strong>Proofreading coverage:</strong> Baseline Telugu dictionary spell-check (
          <code className="font-mono">hunspell-te</code>, 125k words) plus spacing/punctuation
          checks are active. Grammar and department terminology ML models in{' '}
          <code className="font-mono">ml/</code> are not connected yet — verify dictionary flags
          manually (flat wordlists may flag valid inflections or proper nouns).
        </p>
        {!pdfExportAvailable && pdfExportReason && (
          <p>
            <strong>PDF export:</strong> {pdfExportReason}
          </p>
        )}
      </section>

      {documentSummary.language.needs_review && (
        <div
          role="alert"
          className="rounded border border-light-tertiary bg-light-tertiary-container text-light-on-tertiary-container px-gutter-md py-gutter-sm font-body text-body-sm"
        >
          {documentSummary.language.message}
        </div>
      )}

      {actionMsg && (
        <div
          role="status"
          className="rounded border border-light-secondary bg-light-secondary-container/70 text-light-on-secondary-container px-gutter-md py-gutter-sm font-body text-body-sm"
        >
          {actionMsg}
        </div>
      )}

      {loading ? (
        <div className="rounded-lg border border-light-outline-variant p-gutter-xl text-center">
          Loading page {pageNumber}...
        </div>
      ) : error || !page ? (
        <div className="rounded-lg border border-light-error bg-light-error-container text-light-on-error-container p-gutter-lg">
          {error ?? 'Page unavailable.'}
        </div>
      ) : (
        <>
          {page.needs_review && page.ocr_note && (
            <div
              role="alert"
              className="rounded border border-light-tertiary bg-light-tertiary-container text-light-on-tertiary-container px-gutter-md py-gutter-sm font-body text-body-sm"
            >
              <strong>Page {page.page_number} extraction notice:</strong> {page.ocr_note}
            </div>
          )}

          {/* Side-by-side PDF image preview + Telugu text card */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-gutter-lg items-start">
            {/* Rendered Page Image Preview with Normalized BBox Overlay */}
            <article className="rounded-lg bg-light-surface-container-lowest dark:bg-dark-surface-container-low border border-light-outline-variant dark:border-dark-outline-variant p-gutter-md flex flex-col gap-gutter-sm">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <h2 className="font-title text-title-md">Page {page.page_number} Preview</h2>
                  {page.extraction_method === 'ocr' && page.ocr_confidence !== null && (
                    <span
                      className={`px-2 py-0.5 rounded font-label text-label-sm tabular-nums ${
                        page.ocr_confidence < 0.7
                          ? 'bg-light-tertiary-container text-light-on-tertiary-container'
                          : 'bg-light-secondary-container text-light-on-secondary-container'
                      }`}
                    >
                      OCR {Math.round(page.ocr_confidence * 100)}%
                      {page.ocr_language ? ` · ${page.ocr_language}` : ''}
                    </span>
                  )}
                </div>
                <div className="flex items-center gap-2">
                  {page.words.length > 0 && (
                    <label className="inline-flex items-center gap-1 font-label text-label-sm text-light-on-surface-variant cursor-pointer">
                      <input
                        type="checkbox"
                        checked={showWordBoxes}
                        onChange={(e) => setShowWordBoxes(e.target.checked)}
                      />
                      <span>Word boxes</span>
                    </label>
                  )}
                  <span className="font-mono text-label-sm text-light-on-surface-variant">
                    {page.extraction_method} · {page.rotation}°
                  </span>
                </div>
              </div>
              <div className="relative w-full overflow-hidden rounded border border-light-outline-variant bg-white">
                <img
                  src={apiUrl(page.image_url)}
                  alt={`Rendered PDF page ${page.page_number}`}
                  className="w-full h-auto block"
                />
                {showWordBoxes &&
                  page.words.map((w, i) => (
                    <div
                      key={`wb-${i}`}
                      title={
                        w.confidence !== null
                          ? `${w.text} (${Math.round(w.confidence * 100)}%)`
                          : w.text
                      }
                      style={{
                        left: `${w.x0 * 100}%`,
                        top: `${w.y0 * 100}%`,
                        width: `${(w.x1 - w.x0) * 100}%`,
                        height: `${(w.y1 - w.y0) * 100}%`,
                      }}
                      className={`absolute border pointer-events-none ${
                        w.confidence !== null && w.confidence < 0.7
                          ? 'border-light-tertiary bg-light-tertiary-container/30'
                          : 'border-light-primary/60 bg-light-secondary-container/20'
                      }`}
                    />
                  ))}
                {rects.map((r, i) => (
                  <div
                    key={i}
                    style={{
                      left: `${r.x0 * 100}%`,
                      top: `${r.y0 * 100}%`,
                      width: `${(r.x1 - r.x0) * 100}%`,
                      height: `${(r.y1 - r.y0) * 100}%`,
                    }}
                    className="absolute border-2 border-light-error bg-light-error-container/35 pointer-events-none"
                  />
                ))}
              </div>
            </article>

            {/* Editable / Reviewable Telugu Text Card */}
            <article className="rounded-lg bg-light-surface-container-lowest dark:bg-dark-surface-container-low border border-light-outline-variant dark:border-dark-outline-variant p-gutter-lg flex flex-col gap-gutter-md">
              <header className="border-b border-light-outline-variant dark:border-dark-outline-variant pb-gutter-sm flex flex-wrap items-center justify-between gap-gutter-sm">
                <div className="flex items-center gap-gutter-xs">
                  <button
                    type="button"
                    onClick={() => setViewMode('annotated')}
                    className={`px-gutter-sm py-1 rounded font-label text-label-sm ${
                      viewMode === 'annotated'
                        ? 'bg-light-primary text-light-on-primary'
                        : 'bg-light-surface-container dark:bg-dark-surface-container text-light-on-surface dark:text-dark-on-surface'
                    }`}
                  >
                    Highlights
                  </button>
                  <button
                    type="button"
                    onClick={() => setViewMode('reviewed')}
                    className={`px-gutter-sm py-1 rounded font-label text-label-sm ${
                      viewMode === 'reviewed'
                        ? 'bg-light-primary text-light-on-primary'
                        : 'bg-light-surface-container dark:bg-dark-surface-container text-light-on-surface dark:text-dark-on-surface'
                    }`}
                  >
                    Reviewed text
                  </button>
                </div>

                {/* Honest Read-Aloud TTS control */}
                <button
                  type="button"
                  disabled={!teluguVoiceAvailable || !page.extracted_text.trim()}
                  onClick={handleReadAloud}
                  title={
                    teluguVoiceAvailable
                      ? 'Read reviewed text aloud'
                      : 'Speech voice unavailable for this language in your browser'
                  }
                  className="inline-flex items-center gap-1 px-gutter-sm py-1 rounded border border-light-outline-variant dark:border-dark-outline-variant font-label text-label-sm disabled:opacity-50"
                >
                  <span className="material-symbols-outlined text-title-md" aria-hidden="true">
                    {speaking ? 'stop_circle' : 'volume_up'}
                  </span>
                  <span>
                    {teluguVoiceAvailable === false
                      ? 'TTS unavailable'
                      : speaking
                        ? 'Stop audio'
                        : 'Read aloud'}
                  </span>
                </button>
              </header>

              <div className="min-h-[220px] max-h-[460px] overflow-y-auto font-body text-body-lg leading-relaxed whitespace-pre-wrap text-light-on-surface dark:text-dark-on-surface">
                {!page.extracted_text.trim() ? (
                  <p className="font-body text-body-md text-light-on-surface-variant">
                    No selectable text found on this page. Configure local Tesseract with Telugu
                    (`tel`) traineddata to OCR scanned pages.
                  </p>
                ) : viewMode === 'annotated' ? (
                  renderHighlightedCodePoints(
                    page.extracted_text,
                    page.suggestions,
                    activeId,
                    (id) => {
                      setActiveId(id);
                      setEditing(false);
                    },
                  )
                ) : (
                  page.reviewed_text || page.extracted_text
                )}
              </div>

              {/* Active Suggestion Bar (Accept / Edit / Dismiss) */}
              <footer className="border-t border-light-outline-variant dark:border-dark-outline-variant pt-gutter-md flex flex-col gap-gutter-sm">
                {activeSuggestion ? (
                  <>
                    <div className="flex flex-wrap items-start justify-between gap-gutter-sm">
                      <div className="flex flex-col gap-0.5">
                        <span className="font-label text-label-sm text-light-on-surface-variant dark:text-dark-on-surface-variant">
                          {activeSuggestion.issue_type} · {activeSuggestion.decision} ·{' '}
                          <code className="font-mono">{activeSuggestion.source_engine}</code>
                        </span>
                        <p className="font-body text-body-md text-light-on-surface dark:text-dark-on-surface">
                          {activeSuggestion.explanation}
                        </p>
                        <p className="font-mono text-label-sm text-light-on-surface-variant">
                          &quot;{activeSuggestion.original_text.replace(/ /g, '·')}&quot; → &quot;
                          {activeSuggestion.proposed_correction === ''
                            ? '(remove)'
                            : activeSuggestion.proposed_correction.replace(/ /g, '·')}
                          &quot;
                        </p>
                      </div>
                    </div>

                    {editing ? (
                      <div className="flex flex-col gap-gutter-xs">
                        <input
                          type="text"
                          value={editDraft}
                          onChange={(e) => setEditDraft(e.target.value)}
                          className="w-full px-gutter-sm py-2 rounded border border-light-outline-variant dark:border-dark-outline-variant bg-light-surface-container-lowest dark:bg-dark-surface-container font-body text-body-md"
                        />
                        <div className="flex items-center gap-gutter-xs">
                          <button
                            type="button"
                            onClick={() => void handleDecision('edit', editDraft)}
                            className="px-gutter-md py-1.5 rounded bg-light-primary text-light-on-primary font-label text-label-sm"
                          >
                            Save edit
                          </button>
                          <button
                            type="button"
                            onClick={() => setEditing(false)}
                            className="px-gutter-md py-1.5 rounded border border-light-outline-variant font-label text-label-sm"
                          >
                            Cancel
                          </button>
                        </div>
                      </div>
                    ) : (
                      <div className="flex flex-wrap items-center gap-gutter-xs">
                        <button
                          type="button"
                          onClick={() => void handleDecision('accept')}
                          className="px-gutter-md py-1.5 rounded bg-light-primary text-light-on-primary font-label text-label-md hover:bg-light-secondary transition-colors"
                        >
                          Accept
                        </button>
                        <button
                          type="button"
                          onClick={() => {
                            setEditDraft(
                              activeSuggestion.final_text ?? activeSuggestion.proposed_correction,
                            );
                            setEditing(true);
                          }}
                          className="px-gutter-md py-1.5 rounded border border-light-outline-variant bg-light-surface-container-lowest dark:bg-dark-surface-container font-label text-label-md hover:bg-light-surface-container-low transition-colors"
                        >
                          Edit
                        </button>
                        <button
                          type="button"
                          onClick={() => void handleDecision('dismiss')}
                          className="px-gutter-md py-1.5 rounded border border-light-outline-variant bg-light-surface-container-lowest dark:bg-dark-surface-container font-label text-label-md hover:bg-light-surface-container-low transition-colors"
                        >
                          Dismiss
                        </button>
                      </div>
                    )}
                  </>
                ) : (
                  <p className="font-body text-body-sm text-light-on-surface-variant dark:text-dark-on-surface-variant">
                    No spelling, formatting, or punctuation suggestions were found on this page.
                    Grammar ML model is not connected yet.
                  </p>
                )}
              </footer>
            </article>
          </div>

          {/* Centered Page Controls (matching Stitch editing_page) */}
          <div className="flex items-center justify-center gap-gutter-md">
            <button
              type="button"
              disabled={pageNumber <= 1}
              onClick={() => setPageNumber((n) => Math.max(1, n - 1))}
              className="px-gutter-lg py-2.5 rounded bg-light-surface-container-lowest dark:bg-dark-surface-container border border-light-outline-variant dark:border-dark-outline-variant font-label text-label-lg disabled:opacity-40 hover:bg-light-surface-container-low transition-colors"
            >
              Previous
            </button>
            <div className="px-gutter-lg py-2.5 rounded bg-light-surface-container-lowest dark:bg-dark-surface-container border border-light-outline-variant dark:border-dark-outline-variant font-label text-label-sm tabular-nums">
              Page {pageNumber} of {documentSummary.page_count}
            </div>
            <button
              type="button"
              disabled={pageNumber >= documentSummary.page_count}
              onClick={() => setPageNumber((n) => Math.min(documentSummary.page_count, n + 1))}
              className="px-gutter-lg py-2.5 rounded bg-light-surface-container-lowest dark:bg-dark-surface-container border border-light-outline-variant dark:border-dark-outline-variant font-label text-label-lg disabled:opacity-40 hover:bg-light-surface-container-low transition-colors"
            >
              Next
            </button>
          </div>
        </>
      )}

      {/* Reviewer Screening Diagnostics */}
      <details className="rounded border border-light-outline-variant dark:border-dark-outline-variant bg-light-surface-container-low dark:bg-dark-surface-container p-gutter-md">
        <summary className="cursor-pointer font-label text-label-md">
          Screening &amp; language diagnostics (format estimate details)
        </summary>
        <div className="mt-gutter-sm grid grid-cols-1 md:grid-cols-2 gap-gutter-xs">
          {documentSummary.screening.diagnostics.checks.map((chk) => (
            <div
              key={chk.id}
              className="rounded border border-light-outline-variant bg-light-surface-container-lowest dark:bg-dark-surface-container-low p-gutter-sm font-body text-body-sm"
            >
              <div className="flex justify-between gap-2 font-label text-label-sm">
                <span>{chk.label}</span>
                <span className="font-mono">{chk.status}</span>
              </div>
              <p className="text-light-on-surface-variant dark:text-dark-on-surface-variant">
                {chk.explanation}
              </p>
            </div>
          ))}
        </div>
      </details>
    </div>
  );
}
