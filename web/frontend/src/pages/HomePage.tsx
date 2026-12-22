import { useRef, useState, type DragEvent } from 'react';
import {
  deleteDocument,
  uploadPdf,
  type DocumentSummary,
  type HealthResponse,
} from '../api';
import { ReviewWorkspace } from '../components/ReviewWorkspace';
import { ScreeningCard } from '../components/ScreeningCard';

export function HomePage({
  health,
  activeDoc,
  onDocumentLoaded,
  onClearSession,
}: {
  health: HealthResponse | null;
  activeDoc: DocumentSummary | null;
  onDocumentLoaded: (doc: DocumentSummary | null) => void;
  onClearSession: () => void;
}) {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [dragging, setDragging] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [uploadError, setUploadError] = useState<string | null>(null);

  const handleFile = async (file: File) => {
    setUploadError(null);
    if (!file.name.toLowerCase().endsWith('.pdf')) {
      setUploadError('Only PDF files (.pdf) are supported for government-document proofreading.');
      return;
    }
    setUploading(true);
    const res = await uploadPdf(file);
    setUploading(false);
    if (!res.ok) {
      setUploadError(res.message);
      return;
    }
    onDocumentLoaded(res.data);
  };

  const handleDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setDragging(false);
    const file = e.dataTransfer.files?.[0];
    if (file) void handleFile(file);
  };

  const handleRetry = async () => {
    if (activeDoc) {
      await deleteDocument(activeDoc.id);
    }
    onDocumentLoaded(null);
    setUploadError(null);
  };

  if (activeDoc) {
    if (activeDoc.screening.status !== 'accepted') {
      return (
        <main className="flex-1 w-full max-w-6xl mx-auto px-page-margin py-gutter-xl flex flex-col gap-gutter-xl">
          <ScreeningCard
            docId={activeDoc.id}
            filename={activeDoc.original_filename}
            screening={activeDoc.screening}
            humanReviewRequested={activeDoc.human_review_requested}
            onRetry={() => void handleRetry()}
            onHumanReviewRecorded={() =>
              onDocumentLoaded({
                ...activeDoc,
                human_review_requested: true,
              })
            }
          />
        </main>
      );
    }

    return (
      <main className="flex-1 w-full px-page-margin py-gutter-xl flex flex-col gap-gutter-xl">
        <ReviewWorkspace
          documentSummary={activeDoc}
          pdfExportAvailable={health?.capabilities.exports.pdf.available ?? false}
          pdfExportReason={health?.capabilities.exports.pdf.reason ?? null}
          onDocumentUpdated={onDocumentLoaded}
          onClearSession={onClearSession}
        />
      </main>
    );
  }

  return (
    <main className="flex-1 max-w-5xl w-full mx-auto px-page-margin py-section flex flex-col gap-section">
      {/* Hero */}
      <section className="flex flex-col items-center text-center gap-gutter-md">
        <div className="inline-flex items-center gap-gutter-xs px-gutter-md py-1 rounded-full bg-light-secondary-container text-light-on-secondary-container font-label text-label-sm">
          <span className="material-symbols-outlined text-title-md" aria-hidden="true">
            verified
          </span>
          <span>Multilingual government PDF proofreading</span>
        </div>

        <h1 className="font-display text-display-lg-mobile md:text-display-lg text-light-on-surface dark:text-dark-on-surface max-w-3xl">
          Proofread multilingual government PDFs
        </h1>

        <p className="font-body text-body-lg text-light-on-surface-variant dark:text-dark-on-surface-variant max-w-2xl">
          Upload an official government PDF in any supported language. ClearDoc screens whether the
          file appears to match supported government document formatting.
        </p>
      </section>

      {/* Upload Dropzone */}
      <section className="w-full max-w-2xl mx-auto flex flex-col gap-gutter-md">
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={handleDrop}
          className={`rounded-lg border-2 border-dashed p-gutter-xl text-center flex flex-col items-center gap-gutter-md transition-colors ${
            dragging
              ? 'border-light-primary bg-light-secondary-container/40'
              : 'border-light-outline-variant bg-light-surface-container-lowest dark:bg-dark-surface-container-low dark:border-dark-outline-variant'
          }`}
        >
          <span
            className="material-symbols-outlined text-display-lg text-light-primary dark:text-dark-secondary"
            aria-hidden="true"
          >
            upload_file
          </span>

          <div className="flex flex-col gap-1">
            <h2 className="font-headline text-headline-md text-light-on-surface dark:text-dark-on-surface">
              {uploading ? 'Screening & reading PDF...' : 'Upload a government PDF'}
            </h2>
            <p className="font-body text-body-md text-light-on-surface-variant dark:text-dark-on-surface-variant">
              PDF only. Kept private for this session and deleted when cleared, exported with
              cleanup, or expired.
            </p>
          </div>

          <input
            ref={inputRef}
            type="file"
            accept="application/pdf,.pdf"
            className="hidden"
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) void handleFile(f);
              e.target.value = '';
            }}
          />

          <button
            type="button"
            disabled={uploading}
            onClick={() => inputRef.current?.click()}
            className="inline-flex items-center gap-gutter-sm px-gutter-xl py-3 rounded bg-light-primary text-light-on-primary font-label text-label-lg hover:bg-light-secondary disabled:opacity-60 transition-colors"
          >
            <span className="material-symbols-outlined text-title-md" aria-hidden="true">
              picture_as_pdf
            </span>
            <span>{uploading ? 'Processing...' : 'Select government PDF'}</span>
          </button>

          <p className="font-body text-body-sm text-light-on-surface-variant dark:text-dark-on-surface-variant">
            No document uploaded yet. ClearDoc screens formatting before proofreading — screening
            is an estimate, not legal or authenticity verification.
          </p>
        </div>

        {uploadError && (
          <div
            role="alert"
            className="rounded border border-light-error bg-light-error-container text-light-on-error-container px-gutter-md py-gutter-sm font-body text-body-sm"
          >
            {uploadError}
          </div>
        )}
      </section>

      {/* Workflow Cards */}
      <section className="grid grid-cols-1 md:grid-cols-3 gap-gutter-lg">
        <article className="rounded-lg bg-light-surface-container-lowest dark:bg-dark-surface-container-low border border-light-outline-variant dark:border-dark-outline-variant p-gutter-lg flex flex-col gap-gutter-xs">
          <span className="material-symbols-outlined text-headline-md text-light-primary dark:text-dark-secondary" aria-hidden="true">
            fact_check
          </span>
          <h3 className="font-title text-title-lg">Format Screening First</h3>
          <p className="font-body text-body-md text-light-on-surface-variant dark:text-dark-on-surface-variant">
            Combines header text, document ID patterns, optional reference logos, and seal
            appearance before proofreading. Does not prove authenticity.
          </p>
        </article>

        <article className="rounded-lg bg-light-surface-container-lowest dark:bg-dark-surface-container-low border border-light-outline-variant dark:border-dark-outline-variant p-gutter-lg flex flex-col gap-gutter-xs">
          <span className="material-symbols-outlined text-headline-md text-light-primary dark:text-dark-secondary" aria-hidden="true">
            spellcheck
          </span>
          <h3 className="font-title text-title-lg">Human-Controlled Review</h3>
          <p className="font-body text-body-md text-light-on-surface-variant dark:text-dark-on-surface-variant">
            Suggestions never alter the original document automatically. Accept, edit, or dismiss
            each item on the page before exporting.
          </p>
        </article>

        <article className="rounded-lg bg-light-surface-container-lowest dark:bg-dark-surface-container-low border border-light-outline-variant dark:border-dark-outline-variant p-gutter-lg flex flex-col gap-gutter-xs">
          <span className="material-symbols-outlined text-headline-md text-light-primary dark:text-dark-secondary" aria-hidden="true">
            delete_forever
          </span>
          <h3 className="font-title text-title-lg">Temporary &amp; Private</h3>
          <p className="font-body text-body-md text-light-on-surface-variant dark:text-dark-on-surface-variant">
            No permanent upload history or permanent storage of document text. Clear your session
            anytime or delete right after export.
          </p>
        </article>
      </section>
    </main>
  );
}
