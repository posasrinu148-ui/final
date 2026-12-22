import { useState } from 'react';
import { requestHumanReview, type ScreeningResult } from '../api';

export function ScreeningCard({
  docId,
  filename,
  screening,
  humanReviewRequested,
  onRetry,
  onHumanReviewRecorded,
}: {
  docId: string;
  filename: string;
  screening: ScreeningResult;
  humanReviewRequested: boolean;
  onRetry: () => void;
  onHumanReviewRecorded: () => void;
}) {
  const [reviewMsg, setReviewMsg] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);

  const isRejected = screening.status === 'rejected';
  const isUncertain = screening.status === 'uncertain';

  const handleRequestReview = async () => {
    setSubmitting(true);
    const res = await requestHumanReview(docId);
    setSubmitting(false);
    if (res.ok) {
      setReviewMsg(res.message);
      onHumanReviewRecorded();
    } else {
      setReviewMsg(res.message);
    }
  };

  const containerCls = isRejected
    ? 'border-light-error bg-light-error-container/50 text-light-on-error-container'
    : 'border-light-tertiary bg-light-tertiary-container/60 text-light-on-tertiary-container';

  return (
    <section className="w-full max-w-3xl mx-auto rounded-lg bg-light-surface-container-lowest dark:bg-dark-surface-container-low border border-light-outline-variant dark:border-dark-outline-variant p-gutter-xl flex flex-col gap-gutter-lg">
      <div className="flex flex-wrap items-center justify-between gap-gutter-sm">
        <span className="font-label text-label-sm px-2.5 py-1 rounded bg-light-surface-container dark:bg-dark-surface-container text-light-on-surface dark:text-dark-on-surface">
          {screening.label}
        </span>
        <span className="font-body text-body-sm text-light-on-surface-variant dark:text-dark-on-surface-variant">
          {filename}
        </span>
      </div>

      <div className={`rounded-lg border p-gutter-lg flex items-start gap-gutter-md ${containerCls}`}>
        <span className="material-symbols-outlined text-headline-md shrink-0" aria-hidden="true">
          {isRejected ? 'block' : 'help'}
        </span>
        <div className="flex flex-col gap-gutter-xs">
          <h2 className="font-headline text-headline-md">
            {isRejected ? 'Document format not supported' : 'Format screening uncertain'}
          </h2>
          <p className="font-body text-body-lg">{screening.user_message}</p>
          <p className="font-body text-body-sm opacity-90">{screening.disclaimer}</p>
        </div>
      </div>

      <div className="flex flex-wrap items-center gap-gutter-md">
        <button
          type="button"
          onClick={onRetry}
          className="inline-flex items-center gap-gutter-xs px-gutter-lg py-2.5 rounded bg-light-primary text-light-on-primary font-label text-label-md hover:bg-light-secondary transition-colors"
        >
          <span className="material-symbols-outlined text-title-md" aria-hidden="true">
            upload_file
          </span>
          <span>{isRejected ? 'Upload an eligible government PDF' : 'Try another PDF'}</span>
        </button>

        {isUncertain && (
          <button
            type="button"
            disabled={submitting || humanReviewRequested}
            onClick={() => void handleRequestReview()}
            className="inline-flex items-center gap-gutter-xs px-gutter-lg py-2.5 rounded bg-light-surface-container-lowest dark:bg-dark-surface-container text-light-on-surface dark:text-dark-on-surface border border-light-outline-variant dark:border-dark-outline-variant font-label text-label-md hover:bg-light-surface-container-low disabled:opacity-60 transition-colors"
          >
            <span className="material-symbols-outlined text-title-md" aria-hidden="true">
              support_agent
            </span>
            <span>
              {humanReviewRequested
                ? 'Human review requested'
                : submitting
                  ? 'Recording...'
                  : 'Request human review'}
            </span>
          </button>
        )}
      </div>

      {reviewMsg && (
        <div
          role="status"
          className="rounded border border-light-secondary bg-light-secondary-container/70 text-light-on-secondary-container px-gutter-md py-gutter-sm font-body text-body-sm"
        >
          {reviewMsg}
        </div>
      )}

      {/* Keep detailed detection checks tucked inside reviewer diagnostics only */}
      <details className="rounded border border-light-outline-variant dark:border-dark-outline-variant bg-light-surface-container-low dark:bg-dark-surface-container p-gutter-md">
        <summary className="cursor-pointer font-label text-label-md text-light-on-surface dark:text-dark-on-surface">
          Reviewer diagnostics (internal screening estimate)
        </summary>
        <div className="mt-gutter-md flex flex-col gap-gutter-sm">
          <p className="font-body text-body-sm text-light-on-surface-variant dark:text-dark-on-surface-variant">
            Config: <code className="font-mono">{screening.config_name}</code> · Authenticity
            verified: <strong>No</strong>
            {screening.confidence !== null && (
              <>
                {' '}
                · Format estimate score: <strong>{Math.round(screening.confidence * 100)}%</strong>
              </>
            )}
          </p>
          <ul className="flex flex-col gap-gutter-xs">
            {screening.diagnostics.checks.map((chk) => (
              <li
                key={chk.id}
                className="rounded border border-light-outline-variant dark:border-dark-outline-variant bg-light-surface-container-lowest dark:bg-dark-surface-container-low p-gutter-sm flex flex-col gap-0.5"
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="font-label text-label-sm text-light-on-surface dark:text-dark-on-surface">
                    {chk.label} ({chk.category})
                  </span>
                  <span className="font-mono text-label-sm text-light-on-surface-variant dark:text-dark-on-surface-variant">
                    {chk.status}
                  </span>
                </div>
                <p className="font-body text-body-sm text-light-on-surface-variant dark:text-dark-on-surface-variant">
                  {chk.explanation}
                </p>
              </li>
            ))}
          </ul>
        </div>
      </details>
    </section>
  );
}
