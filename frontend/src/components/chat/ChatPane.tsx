import React, { useEffect, useRef, useState } from 'react';
import { Info, RotateCcw, Send } from 'lucide-react';
import type { ChatMessage, LLMProvider, SourceChunk } from '../../types';

interface ChatPaneProps {
  messages: ChatMessage[];
  streaming: boolean;
  hasDocuments: boolean;
  llmProvider: LLMProvider;
  geminiConfigured: boolean;
  onSend: (question: string) => void;
  onNewDialogue: () => void;
  onSelectSource: (source: SourceChunk) => void;
  errorMessage: string | null;
}

export function ChatPane({
  messages,
  streaming,
  hasDocuments,
  llmProvider,
  geminiConfigured,
  onSend,
  onNewDialogue,
  onSelectSource,
  errorMessage,
}: ChatPaneProps) {
  const [input, setInput] = useState('');
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);
  const bottomRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: streaming ? 'auto' : 'smooth', block: 'end' });
  }, [messages.length, messages[messages.length - 1]?.content, streaming]);

  const submit = () => {
    const trimmed = input.trim();
    if (!trimmed || streaming) return;
    onSend(trimmed);
    setInput('');
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      submit();
    }
  };

  const renderAnswerWithInlineChips = (msg: ChatMessage) => {
    const parts = msg.content.split(/(\[\d+\])/g);
    const sourceMap = new Map<number, SourceChunk>();
    (msg.sources || []).forEach((s) => sourceMap.set(s.marker_id, s));

    return parts.map((part, idx) => {
      const match = part.match(/^\[(\d+)\]$/);
      if (match) {
        const markerId = Number(match[1]);
        const src = sourceMap.get(markerId);
        if (src) {
          return (
            <button
              key={idx}
              type="button"
              onClick={() => onSelectSource(src)}
              title={`${src.filename}, page ${src.page_number}`}
              className="inline-flex items-center px-1 mx-0.5 -translate-y-1 rounded-sm bg-accent-soft text-accent font-mono font-medium text-[10px] leading-4 hover:bg-accent hover:text-white transition-colors"
            >
              {markerId}
            </button>
          );
        }
      }
      return <React.Fragment key={idx}>{part}</React.Fragment>;
    });
  };

  return (
    <section aria-label="Research chat" className="flex-1 flex flex-col min-w-0">
      {llmProvider === 'gemini' && (
        <div className="px-4 py-1.5 border-b border-line bg-accent-soft/80 text-[11px] text-ink flex items-center justify-center gap-2">
          <Info className="w-3.5 h-3.5 text-accent shrink-0" aria-hidden="true" />
          <span>
            {geminiConfigured ? (
              <>
                External model active (<strong>Gemini API</strong>): excerpts leave this device. Switch to <strong>Local · Ollama</strong> to stay offline.
              </>
            ) : (
              <>
                <strong>GEMINI_API_KEY</strong> is not set in <code className="font-mono">.env</code>. Add a key or switch to <strong>Local · Ollama</strong>.
              </>
            )}
          </span>
        </div>
      )}

      {messages.length > 0 && (
        <div className="px-4 py-1.5 border-b border-line/60 flex items-center justify-between text-[11px] text-muted bg-canvas/60">
          <span className="editorial-kicker">II · Reading Dialogue</span>
          <button
            type="button"
            onClick={onNewDialogue}
            disabled={streaming}
            className="inline-flex items-center gap-1 hover:text-ink transition-colors disabled:opacity-40"
          >
            <RotateCcw className="w-3 h-3" aria-hidden="true" />
            <span>New dialogue</span>
          </button>
        </div>
      )}

      <div className="flex-1 overflow-y-auto px-3 sm:px-6 lg:px-8 py-6">
        <div className="max-w-[70ch] mx-auto space-y-6">
          {messages.length === 0 ? (
            <div className="paper-sheet rounded px-8 py-14 text-center space-y-4 mt-6">
              <p className="editorial-kicker">II · Reading Dialogue</p>
              <div className="w-12 border-t border-accent mx-auto" />
              <h1 className="font-serif text-2xl sm:text-3xl font-semibold tracking-tight text-ink">
                Inquire within your sources
              </h1>
              <p className="font-serif text-[15px] text-muted max-w-md mx-auto leading-7">
                {hasDocuments
                  ? 'Every statement is anchored to a numbered citation in your library. When the pages stay silent, Vellum replies “I don’t know.”'
                  : 'File a text-searchable PDF in the bibliography on the left to open a cited reading dialogue.'}
              </p>
            </div>
          ) : (
            messages.map((msg) => (
              <article
                key={msg.id}
                aria-live={msg.streaming ? 'polite' : undefined}
                className={msg.role === 'user' ? 'pt-2' : ''}
              >
                {msg.role === 'user' ? (
                  <div className="flex items-baseline gap-3 px-1">
                    <span className="editorial-kicker text-accent shrink-0">Q.</span>
                    <p className="font-serif text-[17px] font-semibold leading-snug text-ink">
                      {msg.content}
                    </p>
                  </div>
                ) : (
                  <div className="paper-sheet rounded px-6 py-5 space-y-4">
                    <div className="flex items-center justify-between pb-2 border-b border-line/70">
                      <span className="editorial-kicker">Response</span>
                      {(msg.retriever_name || msg.latency_ms !== undefined) && (
                        <div className="text-[11px] font-mono tabular-nums text-muted flex items-center gap-2.5">
                          {msg.retriever_name && <span>{msg.retriever_name}</span>}
                          {msg.llm_provider && <span>· {msg.llm_provider}</span>}
                          {msg.latency_ms !== undefined && <span>· {Math.round(msg.latency_ms)} ms</span>}
                        </div>
                      )}
                    </div>

                    <div className="font-serif text-[16px] leading-[1.78] text-ink whitespace-pre-wrap">
                      {renderAnswerWithInlineChips(msg)}
                      {msg.streaming && (
                        <span className="inline-block w-1.5 h-4 ml-1 bg-accent align-middle animate-pulse" />
                      )}
                    </div>

                    {msg.sources && msg.sources.length > 0 && !msg.refused && (
                      <div className="pt-3 space-y-2">
                        <div className="footnote-rule" />
                        <p className="editorial-kicker">References</p>
                        <div className="space-y-1">
                          {msg.sources.map((src) => (
                            <button
                              key={src.chunk_id}
                              type="button"
                              onClick={() => onSelectSource(src)}
                              className="w-full flex items-baseline gap-2 text-left text-xs py-1 px-1.5 rounded hover:bg-subtle/70 text-muted hover:text-ink transition-colors"
                            >
                              <span className="font-mono font-medium text-accent shrink-0">
                                [{src.marker_id}]
                              </span>
                              <span className="font-serif truncate flex-1">{src.filename}</span>
                              <span className="font-mono tabular-nums shrink-0">p. {src.page_number}</span>
                            </button>
                          ))}
                        </div>
                      </div>
                    )}
                  </div>
                )}
              </article>
            ))
          )}

          {errorMessage && (
            <div
              role="alert"
              className="text-sm px-4 py-3 rounded border border-red-300 dark:border-red-900 bg-red-50/80 dark:bg-red-950/40 text-red-900 dark:text-red-200 font-serif"
            >
              {errorMessage}
            </div>
          )}
          <div ref={bottomRef} />
        </div>
      </div>

      <div className="px-3 sm:px-6 py-3 border-t border-line bg-surface">
        <div className="max-w-[70ch] mx-auto flex items-end gap-2">
          <label htmlFor="chat-input" className="sr-only">
            Ask a question about your uploaded PDFs
          </label>
          <textarea
            id="chat-input"
            ref={textareaRef}
            rows={1}
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={handleKeyDown}
            placeholder={
              hasDocuments
                ? 'Pose a question to your library…'
                : 'File a PDF first to pose a question…'
            }
            disabled={streaming}
            className="flex-1 resize-none px-3.5 py-2.5 rounded border border-line bg-canvas/50 font-serif text-[15px] text-ink placeholder:text-muted/65 placeholder:italic disabled:opacity-60"
          />
          <button
            type="button"
            onClick={submit}
            disabled={streaming || !input.trim()}
            aria-label="Send question"
            className="px-4 py-2.5 rounded bg-accent hover:bg-accent-hover text-white text-xs uppercase tracking-[0.1em] font-semibold inline-flex items-center gap-1.5 transition-colors disabled:opacity-50"
          >
            <Send className="w-3.5 h-3.5" aria-hidden="true" />
            <span className="hidden sm:inline">{streaming ? 'Writing…' : 'Ask'}</span>
          </button>
        </div>
      </div>
    </section>
  );
}
