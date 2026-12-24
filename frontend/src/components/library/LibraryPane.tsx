import { useRef, useState } from 'react';
import { AlertTriangle, CheckCircle2, FileText, Trash2, Upload, XCircle } from 'lucide-react';
import { api, ApiError } from '../../api/client';
import type { DocumentItem } from '../../types';

interface LibraryPaneProps {
  documents: DocumentItem[];
  loading: boolean;
  chunkSize: number;
  onChunkSizeChange: (size: number) => void;
  onDocumentsChanged: () => void;
  onSelectDocument: (doc: DocumentItem) => void;
}

export function LibraryPane({
  documents,
  loading,
  chunkSize,
  onChunkSizeChange,
  onDocumentsChanged,
  onSelectDocument,
}: LibraryPaneProps) {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [dragging, setDragging] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [progress, setProgress] = useState(0);
  const [statusMsg, setStatusMsg] = useState<{ kind: 'success' | 'error'; text: string } | null>(null);
  const [deletingId, setDeletingId] = useState<string | null>(null);

  const handleFiles = async (files: FileList | null) => {
    if (!files || files.length === 0) return;
    const file = files[0];
    if (!file.name.toLowerCase().endsWith('.pdf')) {
      setStatusMsg({ kind: 'error', text: 'Only PDF files (.pdf) are supported.' });
      return;
    }

    setUploading(true);
    setProgress(0);
    setStatusMsg(null);
    try {
      const doc = await api.uploadDocumentWithProgress(file, chunkSize, setProgress);
      if (doc.status === 'scanned_no_text') {
        setStatusMsg({
          kind: 'error',
          text: doc.error_message || 'This PDF appears scanned or image-only.',
        });
      } else {
        setStatusMsg({
          kind: 'success',
          text: `Filed "${doc.filename}" (${doc.page_count} pp., ${doc.total_chunks} passages).`,
        });
      }
      onDocumentsChanged();
    } catch (err) {
      setStatusMsg({
        kind: 'error',
        text: err instanceof ApiError ? err.message : 'Upload failed. Please try again.',
      });
    } finally {
      setUploading(false);
      setProgress(0);
      if (fileInputRef.current) fileInputRef.current.value = '';
    }
  };

  const handleDelete = async (doc: DocumentItem) => {
    const confirmed = window.confirm(
      `Remove "${doc.filename}" and all extracted passages, vectors, and citations?`,
    );
    if (!confirmed) return;

    setDeletingId(doc.id);
    setStatusMsg(null);
    try {
      await api.deleteDocument(doc.id);
      setStatusMsg({ kind: 'success', text: `Removed "${doc.filename}".` });
      onDocumentsChanged();
    } catch (err) {
      setStatusMsg({
        kind: 'error',
        text: err instanceof ApiError ? err.message : 'Could not delete document.',
      });
    } finally {
      setDeletingId(null);
    }
  };

  return (
    <aside
      aria-label="Document library"
      className="h-full flex flex-col bg-surface border-r border-line"
    >
      <div className="p-4 border-b border-line space-y-3">
        <div className="flex items-center justify-between pb-2 border-b border-line/70">
          <h2 className="editorial-kicker">I · Bibliography</h2>
          <span className="text-[11px] font-mono tabular-nums text-muted">
            {documents.length} {documents.length === 1 ? 'vol.' : 'vols.'}
          </span>
        </div>

        <label className="flex items-center justify-between text-xs text-muted">
          <span>Passage size</span>
          <select
            value={chunkSize}
            onChange={(e) => onChunkSizeChange(Number(e.target.value))}
            aria-label="Chunk size in tokens"
            className="ml-2 px-2 py-1 rounded border border-line bg-canvas/60 text-ink font-mono text-[11px]"
          >
            <option value={250}>250 tok</option>
            <option value={500}>500 tok</option>
            <option value={1000}>1000 tok</option>
          </select>
        </label>

        <div
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragging(false);
            handleFiles(e.dataTransfer.files);
          }}
          className={`rounded border border-dashed p-3.5 text-center transition-colors ${
            dragging ? 'border-accent bg-accent-soft' : 'border-line-strong bg-canvas/40 hover:border-accent'
          }`}
        >
          <input
            ref={fileInputRef}
            type="file"
            accept=".pdf,application/pdf"
            className="sr-only"
            id="pdf-upload-input"
            onChange={(e) => handleFiles(e.target.files)}
          />
          <Upload className="w-4 h-4 mx-auto mb-1.5 text-accent" aria-hidden="true" />
          <label
            htmlFor="pdf-upload-input"
            className="block text-xs font-serif font-medium text-ink cursor-pointer hover:underline"
          >
            File a PDF or drop here
          </label>
          <p className="text-[11px] text-muted mt-0.5">Text-searchable PDF</p>

          {uploading && (
            <div className="mt-2.5" aria-live="polite">
              <div className="w-full h-1 bg-subtle overflow-hidden rounded-sm">
                <div
                  className="h-full bg-accent transition-all duration-150"
                  style={{ width: `${progress}%` }}
                />
              </div>
              <p className="text-[11px] text-muted mt-1 font-mono tabular-nums">Filing {progress}%…</p>
            </div>
          )}
        </div>

        {statusMsg && (
          <div
            role={statusMsg.kind === 'error' ? 'alert' : 'status'}
            className={`text-xs px-2.5 py-2 rounded border ${
              statusMsg.kind === 'error'
                ? 'border-red-300 dark:border-red-900 bg-red-50/70 dark:bg-red-950/40 text-red-900 dark:text-red-200'
                : 'border-emerald-300 dark:border-emerald-900 bg-emerald-50/70 dark:bg-emerald-950/40 text-emerald-900 dark:text-emerald-200'
            }`}
          >
            {statusMsg.text}
          </div>
        )}
      </div>

      <div className="flex-1 overflow-y-auto px-3 py-2 divide-y divide-line/80">
        {loading ? (
          <div className="p-4 text-xs font-serif italic text-muted">Loading library index…</div>
        ) : documents.length === 0 ? (
          <div className="p-6 text-center font-serif italic text-xs text-muted leading-relaxed">
            No volumes filed yet. Add a lecture PDF, paper, or chapter to begin reading.
          </div>
        ) : (
          documents.map((doc, idx) => (
            <div key={doc.id} className="py-3 px-1 group">
              <div className="flex items-start justify-between gap-2">
                <button
                  type="button"
                  onClick={() => onSelectDocument(doc)}
                  className="flex items-start gap-2 text-left min-w-0 flex-1"
                >
                  <span className="font-mono text-[10px] text-muted mt-0.5 tabular-nums shrink-0">
                    [{idx + 1}]
                  </span>
                  <span className="font-serif text-[13px] font-medium text-ink group-hover:text-accent break-words leading-snug transition-colors">
                    {doc.filename}
                  </span>
                </button>
                <button
                  type="button"
                  onClick={() => handleDelete(doc)}
                  disabled={deletingId === doc.id}
                  aria-label={`Delete ${doc.filename}`}
                  className="p-1 rounded text-muted hover:text-red-700 dark:hover:text-red-400 transition-colors shrink-0 disabled:opacity-40"
                >
                  <Trash2 className="w-3.5 h-3.5" />
                </button>
              </div>

              <div className="mt-1.5 pl-6 flex flex-wrap items-center gap-1.5 text-[11px] text-muted font-mono tabular-nums">
                <FileText className="w-3 h-3 opacity-60" aria-hidden="true" />
                <span>{doc.page_count}pp</span>
                <span>·</span>
                <span>{doc.total_chunks}ch</span>
                <span>·</span>
                {doc.status === 'ready' ? (
                  <span className="inline-flex items-center gap-1 font-sans text-emerald-800 dark:text-emerald-400">
                    <CheckCircle2 className="w-3 h-3" aria-hidden="true" />
                    Indexed
                  </span>
                ) : doc.status === 'scanned_no_text' ? (
                  <span className="inline-flex items-center gap-1 font-sans text-amber-800 dark:text-amber-400">
                    <AlertTriangle className="w-3 h-3" aria-hidden="true" />
                    Scanned
                  </span>
                ) : (
                  <span className="inline-flex items-center gap-1 font-sans text-red-800 dark:text-red-400">
                    <XCircle className="w-3 h-3" aria-hidden="true" />
                    Error
                  </span>
                )}
              </div>

              {doc.status === 'ready' && !doc.vector_indexed && (
                <div className="mt-1.5 ml-6 text-[10px] font-mono text-muted">
                  lexical index only (BM25) · vectors not installed
                </div>
              )}

              {doc.truncated_chunks > 0 && (
                <div className="mt-1.5 ml-6 flex items-start gap-1.5 text-[11px] text-amber-900 dark:text-amber-300 bg-highlight-bg/60 border-l-2 border-highlight-bar px-2 py-1 rounded-sm">
                  <AlertTriangle className="w-3 h-3 shrink-0 mt-0.5" aria-hidden="true" />
                  <span>{doc.truncated_chunks} passages exceed encoder cap</span>
                </div>
              )}

              {doc.error_message && (
                <p className="mt-1.5 pl-6 text-[11px] font-serif italic text-amber-900 dark:text-amber-300 leading-snug">
                  {doc.error_message}
                </p>
              )}
            </div>
          ))
        )}
      </div>
    </aside>
  );
}
