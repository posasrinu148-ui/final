import { useCallback, useEffect, useState } from 'react';
import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom';
import {
  clearTemporarySession,
  fetchHealth,
  type DocumentSummary,
  type HealthResponse,
} from './api';
import { Navbar } from './components/Navbar';
import { HomePage } from './pages/HomePage';

export function App() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [activeDoc, setActiveDoc] = useState<DocumentSummary | null>(null);

  const loadHealth = useCallback(async () => {
    const res = await fetchHealth();
    if (res.ok) {
      setHealth(res.data);
    } else {
      setHealth(null);
    }
  }, []);

  useEffect(() => {
    void loadHealth();
  }, [loadHealth]);

  const handleClearSession = useCallback(async () => {
    await clearTemporarySession();
    setActiveDoc(null);
  }, []);

  return (
    <BrowserRouter>
      <div className="min-h-screen flex flex-col bg-light-background text-light-on-background dark:bg-dark-background dark:text-dark-on-background">
        <Navbar
          hasDocument={activeDoc !== null}
          onClearSession={() => void handleClearSession()}
        />
        <Routes>
          <Route
            path="/"
            element={
              <HomePage
                health={health}
                activeDoc={activeDoc}
                onDocumentLoaded={setActiveDoc}
                onClearSession={() => void handleClearSession()}
              />
            }
          />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
        <footer className="border-t border-light-outline-variant dark:border-dark-outline-variant py-gutter-md px-page-margin text-center font-body text-body-sm text-light-on-surface-variant dark:text-dark-on-surface-variant">
          ClearDoc · Multilingual Government Document Proofreading
        </footer>
      </div>
    </BrowserRouter>
  );
}
