import { lazy, Suspense, useCallback, useEffect, useState } from 'react';
import { BarChart3, BookOpen, FolderOpen, LogOut, MessageSquare, Moon, Sun } from 'lucide-react';
import { api, streamChat } from './api/client';
import { ChatPane } from './components/chat/ChatPane';
import { LibraryPane } from './components/library/LibraryPane';
import { SourceViewer } from './components/sources/SourceViewer';
import { useTheme } from './hooks/useTheme';
import { AuthPage } from './pages/AuthPage';
import type { ChatMessage, DocumentItem, LLMProvider, RetrieverName, SourceChunk, User } from './types';

// Lazy-load the Evaluation Dashboard so Recharts isn't downloaded on initial Workspace load.
const EvaluationPage = lazy(() =>
  import('./pages/EvaluationPage').then((mod) => ({ default: mod.EvaluationPage })),
);

export default function App() {
  const { theme, toggleTheme } = useTheme();
  const [user, setUser] = useState<User | null>(null);
  const [authChecked, setAuthChecked] = useState(false);

  const [view, setView] = useState<'workspace' | 'evaluation'>('workspace');
  const [documents, setDocuments] = useState<DocumentItem[]>([]);
  const [docsLoading, setDocsLoading] = useState(false);
  const [retriever, setRetriever] = useState<RetrieverName>('bm25');
  const [llmProvider, setLlmProvider] = useState<LLMProvider>('ollama');
  const [geminiConfigured, setGeminiConfigured] = useState(false);
  const [chunkSize, setChunkSize] = useState<number>(500);

  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [conversationId, setConversationId] = useState<string | null>(null);
  const [streaming, setStreaming] = useState(false);
  const [chatError, setChatError] = useState<string | null>(null);
  const [selectedSource, setSelectedSource] = useState<SourceChunk | null>(null);

  const [mobileDrawer, setMobileDrawer] = useState<'library' | 'sources' | null>(null);

  useEffect(() => {
    Promise.allSettled([api.me(), api.health()]).then(([meRes, healthRes]) => {
      if (meRes.status === 'fulfilled') setUser(meRes.value);
      if (healthRes.status === 'fulfilled') {
        setGeminiConfigured(healthRes.value.gemini_configured);
        const defaultProvider =
          healthRes.value.llm_provider === 'gemini' && !healthRes.value.gemini_configured
            ? 'ollama'
            : healthRes.value.llm_provider;
        setLlmProvider(defaultProvider);
        setChunkSize(healthRes.value.default_chunk_size);
      }
      setAuthChecked(true);
    });
  }, []);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setMobileDrawer(null);
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, []);

  const loadDocuments = useCallback(async () => {
    setDocsLoading(true);
    try {
      setDocuments(await api.listDocuments());
    } finally {
      setDocsLoading(false);
    }
  }, []);

  useEffect(() => {
    if (user) loadDocuments();
  }, [user, loadDocuments]);

  const handleLogout = async () => {
    await api.logout();
    setUser(null);
    setDocuments([]);
    setMessages([]);
    setConversationId(null);
    setSelectedSource(null);
  };

  const handleSendQuestion = async (question: string) => {
    setChatError(null);
    const userMsg: ChatMessage = {
      id: `u-${Date.now()}`,
      role: 'user',
      content: question,
      citations: [],
    };
    const assistantId = `a-${Date.now()}`;
    const assistantMsg: ChatMessage = {
      id: assistantId,
      role: 'assistant',
      content: '',
      citations: [],
      sources: [],
      streaming: true,
      retriever_name: retriever,
      llm_provider: llmProvider,
    };

    setMessages((prev) => [...prev, userMsg, assistantMsg]);
    setStreaming(true);

    await streamChat(
      {
        question,
        conversationId,
        retriever,
        chunkSize,
        llmProvider,
      },
      {
        onMeta: (meta) => setConversationId(meta.conversation_id),
        onSources: (sources) => {
          setMessages((prev) =>
            prev.map((m) => (m.id === assistantId ? { ...m, sources } : m)),
          );
          if (sources.length > 0 && !selectedSource) {
            setSelectedSource(sources[0]);
          }
        },
        onToken: (text) => {
          setMessages((prev) =>
            prev.map((m) => (m.id === assistantId ? { ...m, content: m.content + text } : m)),
          );
        },
        onDone: (payload) => {
          setMessages((prev) =>
            prev.map((m) =>
              m.id === assistantId
                ? {
                    ...m,
                    content: payload.answer,
                    citations: payload.citations,
                    refused: payload.refused,
                    latency_ms: payload.latency_ms,
                    streaming: false,
                  }
                : m,
            ),
          );
          setStreaming(false);
        },
        onError: (msg) => {
          setChatError(msg);
          setMessages((prev) => prev.filter((m) => m.id !== assistantId));
          setStreaming(false);
        },
      },
    );
  };

  if (!authChecked) {
    return (
      <div className="min-h-screen bg-canvas text-muted flex items-center justify-center text-sm">
        Loading Vellum…
      </div>
    );
  }

  if (!user) {
    return <AuthPage onAuthenticated={setUser} theme={theme} onToggleTheme={toggleTheme} />;
  }

  const handleSelectDocument = (doc: DocumentItem) => {
    if (doc.status !== 'ready') return;
    setSelectedSource({
      marker_id: 1,
      chunk_id: doc.id,
      doc_id: doc.id,
      filename: doc.filename,
      page_number: 1,
      char_start: 0,
      char_end: 0,
      text: '',
      score: 0,
      retriever_name: 'library',
    });
    setMobileDrawer('sources');
  };

  const handleNewDialogue = () => {
    setMessages([]);
    setConversationId(null);
    setChatError(null);
    setSelectedSource(null);
  };

  return (
    <div className="h-screen flex flex-col text-ink overflow-hidden">
      <header className="h-14 px-3 sm:px-5 bg-surface border-b border-line flex items-center justify-between gap-2 shrink-0">
        <div className="flex items-center gap-2 sm:gap-4 shrink-0">
          <div className="flex items-center gap-2 shrink-0">
            <BookOpen className="w-4 h-4 text-accent" aria-hidden="true" />
            <span className="hidden sm:inline font-serif font-semibold tracking-tight text-lg">Vellum</span>
          </div>

          <nav aria-label="Primary" className="flex items-center gap-1 shrink-0 border-l border-line pl-2 sm:pl-4">
            <button
              type="button"
              onClick={() => setView('workspace')}
              aria-label="Workspace"
              aria-current={view === 'workspace' ? 'page' : undefined}
              className={`inline-flex items-center gap-1.5 px-2.5 h-8 text-xs uppercase tracking-[0.08em] font-semibold border-b-2 transition-colors shrink-0 ${
                view === 'workspace'
                  ? 'border-accent text-ink'
                  : 'border-transparent text-muted hover:text-ink'
              }`}
            >
              <MessageSquare className="w-3.5 h-3.5" aria-hidden="true" />
              <span className="hidden sm:inline">Reading</span>
            </button>
            <button
              type="button"
              onClick={() => setView('evaluation')}
              aria-label="Evaluation"
              aria-current={view === 'evaluation' ? 'page' : undefined}
              className={`inline-flex items-center gap-1.5 px-2.5 h-8 text-xs uppercase tracking-[0.08em] font-semibold border-b-2 transition-colors shrink-0 ${
                view === 'evaluation'
                  ? 'border-accent text-ink'
                  : 'border-transparent text-muted hover:text-ink'
              }`}
            >
              <BarChart3 className="w-3.5 h-3.5" aria-hidden="true" />
              <span className="hidden sm:inline">Evaluation</span>
            </button>
          </nav>
        </div>

        <div className="flex items-center gap-1.5 sm:gap-2 shrink-0">
          {view === 'workspace' && (
            <>
              <select
                value={retriever}
                onChange={(e) => setRetriever(e.target.value as RetrieverName)}
                aria-label="Retrieval method"
                className="hidden md:block h-8 min-w-[92px] px-2.5 rounded border border-line bg-canvas/70 text-xs font-mono text-ink cursor-pointer whitespace-nowrap shrink-0"
              >
                <option value="bm25">BM25</option>
                <option value="dense">Dense</option>
                <option value="hybrid_rrf">Hybrid (RRF)</option>
                <option value="hybrid_rerank">Hybrid + Rerank</option>
              </select>

              <button
                type="button"
                onClick={() => setMobileDrawer('library')}
                aria-label="Open library drawer"
                className="lg:hidden h-8 w-8 inline-flex items-center justify-center rounded border border-line text-muted hover:text-ink shrink-0"
              >
                <FolderOpen className="w-4 h-4" />
              </button>
            </>
          )}

          <select
            value={llmProvider}
            onChange={(e) => setLlmProvider(e.target.value as LLMProvider)}
            aria-label="LLM provider"
            className={`hidden sm:block h-8 min-w-[132px] px-2.5 rounded border text-xs font-medium cursor-pointer whitespace-nowrap shrink-0 ${
              llmProvider === 'gemini'
                ? 'border-accent bg-accent-soft text-accent'
                : 'border-line bg-canvas/70 text-ink'
            }`}
          >
            <option value="ollama">Local · Ollama</option>
            <option value="gemini">External · Gemini</option>
          </select>

          <button
            type="button"
            onClick={toggleTheme}
            aria-label={`Switch to ${theme === 'light' ? 'dark' : 'light'} theme`}
            className="h-8 w-8 inline-flex items-center justify-center rounded border border-line hover:border-line-strong transition-colors shrink-0"
          >
            {theme === 'light' ? <Moon className="w-3.5 h-3.5" /> : <Sun className="w-3.5 h-3.5" />}
          </button>

          <button
            type="button"
            onClick={handleLogout}
            aria-label="Sign out"
            title={`Signed in as ${user.email}`}
            className="h-8 w-8 inline-flex items-center justify-center rounded border border-line text-muted hover:text-ink hover:border-line-strong transition-colors shrink-0"
          >
            <LogOut className="w-3.5 h-3.5" />
          </button>
        </div>
      </header>

      {/* Mobile model & retriever bar (prevents header crowding below 640px) */}
      <div className="sm:hidden px-3 py-2 bg-surface border-b border-line flex items-center gap-2 shrink-0">
        {view === 'workspace' && (
          <select
            value={retriever}
            onChange={(e) => setRetriever(e.target.value as RetrieverName)}
            aria-label="Retrieval method"
            className="flex-1 h-8 px-2 rounded-lg border border-line bg-canvas text-xs text-ink min-w-0"
          >
            <option value="bm25">BM25</option>
            <option value="dense">Dense</option>
            <option value="hybrid_rrf">Hybrid (RRF)</option>
            <option value="hybrid_rerank">Hybrid + Rerank</option>
          </select>
        )}
        <select
          value={llmProvider}
          onChange={(e) => setLlmProvider(e.target.value as LLMProvider)}
          aria-label="LLM provider"
          className={`flex-1 h-8 px-2 rounded-lg border text-xs font-medium min-w-0 ${
            llmProvider === 'gemini'
              ? 'border-accent bg-accent-soft text-accent'
              : 'border-line bg-canvas text-ink'
          }`}
        >
          <option value="ollama">Local · Ollama</option>
          <option value="gemini">External · Gemini</option>
        </select>
      </div>

      {view === 'evaluation' ? (
        <Suspense
          fallback={
            <main className="flex-1 flex items-center justify-center bg-canvas text-sm text-muted">
              Loading evaluation dashboard…
            </main>
          }
        >
          <EvaluationPage llmProvider={llmProvider} />
        </Suspense>
      ) : (
        <div className="flex-1 flex min-h-0 relative">
          {/* Desktop left library */}
          <div className="hidden lg:block w-[280px] shrink-0 h-full">
            <LibraryPane
              documents={documents}
              loading={docsLoading}
              chunkSize={chunkSize}
              onChunkSizeChange={setChunkSize}
              onDocumentsChanged={loadDocuments}
              onSelectDocument={handleSelectDocument}
            />
          </div>

          {/* Center chat */}
          <ChatPane
            messages={messages}
            streaming={streaming}
            hasDocuments={documents.some((d) => d.status === 'ready')}
            llmProvider={llmProvider}
            geminiConfigured={geminiConfigured}
            onSend={handleSendQuestion}
            onNewDialogue={handleNewDialogue}
            onSelectSource={(src) => {
              setSelectedSource(src);
              setMobileDrawer('sources');
            }}
            errorMessage={chatError}
          />

          {/* Desktop right source viewer */}
          <div className="hidden lg:block w-[400px] shrink-0 h-full">
            <SourceViewer selectedSource={selectedSource} />
          </div>

          {/* Mobile slide-over drawers */}
          {mobileDrawer === 'library' && (
            <div className="lg:hidden fixed inset-0 z-40 flex">
              <div className="w-[290px] max-w-[85vw] h-full shadow-xl">
                <LibraryPane
                  documents={documents}
                  loading={docsLoading}
                  chunkSize={chunkSize}
                  onChunkSizeChange={setChunkSize}
                  onDocumentsChanged={loadDocuments}
                  onSelectDocument={handleSelectDocument}
                />
              </div>
              <button
                type="button"
                aria-label="Close drawer"
                className="flex-1 bg-black/40"
                onClick={() => setMobileDrawer(null)}
              />
            </div>
          )}

          {mobileDrawer === 'sources' && (
            <div className="lg:hidden fixed inset-0 z-40 flex justify-end">
              <button
                type="button"
                aria-label="Close drawer"
                className="flex-1 bg-black/40"
                onClick={() => setMobileDrawer(null)}
              />
              <div className="w-[360px] max-w-[90vw] h-full shadow-xl">
                <SourceViewer
                  selectedSource={selectedSource}
                  onClose={() => setMobileDrawer(null)}
                />
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
