export function Navbar({
  hasDocument,
  onClearSession,
}: {
  hasDocument: boolean;
  onClearSession: () => void;
}) {
  const toggleDarkMode = () => {
    document.documentElement.classList.toggle('dark');
  };

  return (
    <nav className="w-full bg-light-secondary-container dark:bg-dark-secondary-container border-b border-light-outline-variant dark:border-dark-outline-variant">
      <div className="max-w-7xl mx-auto px-page-margin py-gutter-md flex items-center justify-between gap-gutter-md min-h-[72px]">
        <div className="flex items-center gap-gutter-sm">
          <img
            src="/cleardoc-logo.png"
            alt="ClearDoc logo"
            className="w-10 h-10 rounded object-cover"
          />
          <div className="flex flex-col">
            <span className="font-title text-title-lg text-light-on-surface dark:text-dark-on-surface leading-tight">
              ClearDoc
            </span>
            <span className="font-label text-label-sm text-light-on-secondary-container dark:text-dark-on-secondary-container">
              Multilingual Government Document Proofreading
            </span>
          </div>
        </div>

        <div className="flex items-center gap-gutter-sm">
          {hasDocument && (
            <button
              type="button"
              onClick={onClearSession}
              className="inline-flex items-center gap-gutter-xs px-gutter-md py-2 rounded bg-light-surface-container-lowest dark:bg-dark-surface-container text-light-on-surface dark:text-dark-on-surface border border-light-outline-variant dark:border-dark-outline-variant font-label text-label-md hover:bg-light-error-container hover:text-light-on-error-container transition-colors"
            >
              <span className="material-symbols-outlined text-title-md" aria-hidden="true">
                delete_sweep
              </span>
              <span>Clear session</span>
            </button>
          )}

          <button
            type="button"
            aria-label="Toggle dark mode"
            onClick={toggleDarkMode}
            className="inline-flex items-center justify-center w-10 h-10 rounded-full bg-light-surface-container-lowest dark:bg-dark-surface-container text-light-on-surface dark:text-dark-on-surface border border-light-outline-variant dark:border-dark-outline-variant hover:bg-light-surface-container-low dark:hover:bg-dark-surface-container-high transition-colors"
          >
            <span className="material-symbols-outlined text-title-lg" aria-hidden="true">
              dark_mode
            </span>
          </button>
        </div>
      </div>
    </nav>
  );
}
