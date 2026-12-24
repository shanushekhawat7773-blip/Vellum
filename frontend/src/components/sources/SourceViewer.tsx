import { useEffect, useState } from 'react';
import { BookMarked, FileImage, FileText, X } from 'lucide-react';
import { api, ApiError } from '../../api/client';
import type { PageContent, SourceChunk } from '../../types';

interface SourceViewerProps {
  selectedSource: SourceChunk | null;
  onClose?: () => void;
}

export function SourceViewer({ selectedSource, onClose }: SourceViewerProps) {
  const [pageData, setPageData] = useState<PageContent | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [viewMode, setViewMode] = useState<'text' | 'image'>('text');

  useEffect(() => {
    if (!selectedSource) {
      setPageData(null);
      setError(null);
      return;
    }

    let cancelled = false;
    setLoading(true);
    setError(null);
    api
      .getPage(selectedSource.doc_id, selectedSource.page_number)
      .then((data) => {
        if (!cancelled) setPageData(data);
      })
      .catch((err) => {
        if (!cancelled) {
          setError(err instanceof ApiError ? err.message : 'Unable to load source page.');
        }
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, [selectedSource?.doc_id, selectedSource?.page_number]);

  const renderHighlightedText = () => {
    if (!pageData || !selectedSource) return null;
    const text = pageData.text;
    const start = Math.max(0, Math.min(selectedSource.char_start, text.length));
    const end = Math.max(start, Math.min(selectedSource.char_end, text.length));

    if (end > start) {
      return (
        <div className="font-serif text-[14.5px] leading-[1.82] whitespace-pre-wrap text-ink">
          <span>{text.slice(0, start)}</span>
          <mark className="paper-highlight">{text.slice(start, end)}</mark>
          <span>{text.slice(end)}</span>
        </div>
      );
    }

    return (
      <div className="font-serif text-[14.5px] leading-[1.82] whitespace-pre-wrap text-ink">
        {text}
      </div>
    );
  };

  return (
    <aside
      aria-label="Source viewer"
      className="h-full flex flex-col bg-surface border-l border-line"
    >
      <div className="p-4 border-b border-line flex items-center justify-between gap-2">
        <div className="min-w-0">
          <h2 className="editorial-kicker">III · Source Folio</h2>
          {selectedSource && (
            <p className="font-serif text-xs font-medium text-ink truncate mt-1">
              {selectedSource.filename} <span className="font-mono text-muted">· p. {selectedSource.page_number}</span>
            </p>
          )}
        </div>
        <div className="flex items-center gap-1 shrink-0">
          {selectedSource && (
            <div className="flex rounded border border-line bg-canvas/60 p-0.5" role="group" aria-label="View mode">
              <button
                type="button"
                onClick={() => setViewMode('text')}
                aria-label="Show extracted text"
                className={`p-1.5 rounded-sm ${viewMode === 'text' ? 'bg-surface text-accent shadow-sm' : 'text-muted hover:text-ink'}`}
              >
                <FileText className="w-3.5 h-3.5" />
              </button>
              <button
                type="button"
                onClick={() => setViewMode('image')}
                aria-label="Show rendered PDF page"
                className={`p-1.5 rounded-sm ${viewMode === 'image' ? 'bg-surface text-accent shadow-sm' : 'text-muted hover:text-ink'}`}
              >
                <FileImage className="w-3.5 h-3.5" />
              </button>
            </div>
          )}
          {onClose && (
            <button
              type="button"
              onClick={onClose}
              aria-label="Close source viewer"
              className="p-1.5 rounded text-muted hover:text-ink lg:hidden"
            >
              <X className="w-4 h-4" />
            </button>
          )}
        </div>
      </div>

      {!selectedSource ? (
        <div className="flex-1 flex flex-col items-center justify-center p-8 text-center text-muted">
          <BookMarked className="w-7 h-7 mb-3 opacity-45" aria-hidden="true" />
          <p className="font-serif text-sm font-semibold text-ink mb-1">No passage open</p>
          <p className="font-serif italic text-xs leading-relaxed">
            Select any superscript citation or reference row to open the exact page with its passage highlighted.
          </p>
        </div>
      ) : (
        <>
          <div className="px-4 py-1.5 bg-subtle/80 border-b border-line flex items-center justify-between text-[11px] font-mono tabular-nums text-muted">
            <span>
              [{selectedSource.marker_id}] {selectedSource.retriever_name}
            </span>
            <span>score {selectedSource.score.toFixed(4)}</span>
          </div>

          <div className="flex-1 overflow-y-auto p-5 bg-canvas/35">
            {loading && <p className="font-serif italic text-xs text-muted">Turning to page {selectedSource.page_number}…</p>}
            {error && (
              <div role="alert" className="text-xs p-3 rounded border border-red-300 dark:border-red-900 bg-red-50/80 dark:bg-red-950/40 text-red-900 dark:text-red-200">
                {error}
              </div>
            )}
            {!loading && !error && viewMode === 'text' && (
              <div className="paper-sheet rounded px-5 py-6">
                <div className="flex items-center justify-between pb-2 mb-4 border-b border-line/70 text-[10px] font-mono uppercase tracking-widest text-muted">
                  <span className="truncate pr-2">{selectedSource.filename}</span>
                  <span className="shrink-0">Page {selectedSource.page_number}</span>
                </div>
                {renderHighlightedText()}
              </div>
            )}
            {!loading && !error && viewMode === 'image' && (
              <img
                src={api.pageImageUrl(selectedSource.doc_id, selectedSource.page_number)}
                alt={`${selectedSource.filename} page ${selectedSource.page_number}`}
                loading="lazy"
                className="w-full rounded paper-sheet bg-white"
              />
            )}
          </div>
        </>
      )}
    </aside>
  );
}
