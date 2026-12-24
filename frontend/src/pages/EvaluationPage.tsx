import { useEffect, useState } from 'react';
import { BarChart3, Download, Play, Trash2, UploadCloud } from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { api, ApiError } from '../api/client';
import type { EvalRun, LLMProvider, RetrieverName } from '../types';

const ALL_RETRIEVERS: { id: RetrieverName; label: string }[] = [
  { id: 'bm25', label: 'BM25' },
  { id: 'dense', label: 'Dense' },
  { id: 'hybrid_rrf', label: 'Hybrid (RRF)' },
  { id: 'hybrid_rerank', label: 'Hybrid + Rerank' },
];

interface EvaluationPageProps {
  llmProvider: LLMProvider;
}

export function EvaluationPage({ llmProvider }: EvaluationPageProps) {
  const [runs, setRuns] = useState<EvalRun[]>([]);
  const [loading, setLoading] = useState(true);
  const [csvFile, setCsvFile] = useState<File | null>(null);
  const [selectedRetrievers, setSelectedRetrievers] = useState<RetrieverName[]>(['bm25', 'hybrid_rrf']);
  const [chunkSize, setChunkSize] = useState(500);
  const [includeLlm, setIncludeLlm] = useState(false);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [expandedRunId, setExpandedRunId] = useState<string | null>(null);

  const loadRuns = async () => {
    setLoading(true);
    try {
      setRuns(await api.listEvalRuns());
    } catch (err) {
      setError(err instanceof ApiError ? err.message : 'Unable to load evaluation history.');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadRuns();
  }, []);

  const toggleRetriever = (id: RetrieverName) => {
    setSelectedRetrievers((prev) =>
      prev.includes(id) ? prev.filter((r) => r !== id) : [...prev, id],
    );
  };

  const handleRun = async () => {
    if (!csvFile) {
      setError('Upload an evaluation CSV file first.');
      return;
    }
    if (selectedRetrievers.length === 0) {
      setError('Select at least one retriever.');
      return;
    }
    setRunning(true);
    setError(null);
    try {
      await api.runEvaluation(csvFile, selectedRetrievers, chunkSize, includeLlm, llmProvider);
      await loadRuns();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : 'Evaluation run failed.');
    } finally {
      setRunning(false);
    }
  };

  const handleDelete = async (id: string) => {
    await api.deleteEvalRun(id);
    setRuns((prev) => prev.filter((r) => r.id !== id));
  };

  const chartData = runs.slice(0, 12).map((run) => ({
    label: `${run.retriever_name} (${run.chunk_size_config})`,
    recall5: run.metrics.recall_at_5 ?? 0,
    mrr: run.metrics.mrr ?? 0,
    latencyMs: run.metrics.latency_retrieval_p50_ms ?? 0,
  }));

  const latest = runs[0];
  const fmtPct = (v: number | null | undefined) => (v === null || v === undefined ? '—' : `${(v * 100).toFixed(1)}%`);

  return (
    <main className="flex-1 overflow-y-auto p-4 sm:p-8">
      <div className="max-w-5xl mx-auto space-y-6">
        <header className="pb-4 border-b border-line-strong flex flex-col sm:flex-row sm:items-end justify-between gap-4">
          <div>
            <p className="editorial-kicker mb-1">Empirical Benchmark Ledger</p>
            <h1 className="font-serif text-3xl font-semibold tracking-tight text-ink">
              Retrieval Evaluation
            </h1>
            <p className="font-serif text-sm text-muted mt-1">
              Measured Recall@5, MRR, refusal accuracy, citation accuracy, and latency from your own CSV. Zero synthetic figures.
            </p>
          </div>
          <a
            href="/api/evaluation/template"
            className="inline-flex items-center gap-2 px-3 py-1.5 rounded border border-line bg-surface hover:border-accent text-xs font-medium text-ink transition-colors self-start"
          >
            <Download className="w-3.5 h-3.5 text-accent" aria-hidden="true" />
            CSV template
          </a>
        </header>

        <section className="paper-sheet rounded p-5 space-y-4">
          <div className="grid md:grid-cols-3 gap-4">
            <label className="flex flex-col gap-1.5">
              <span className="editorial-kicker">Dataset (CSV)</span>
              <span className="flex items-center gap-2 px-3 py-2 rounded border border-dashed border-line-strong bg-canvas/50 text-xs text-muted cursor-pointer hover:border-accent">
                <UploadCloud className="w-4 h-4 text-accent shrink-0" aria-hidden="true" />
                <span className="truncate font-serif">{csvFile ? csvFile.name : 'Choose CSV file…'}</span>
                <input
                  type="file"
                  accept=".csv,text/csv"
                  className="sr-only"
                  onChange={(e) => setCsvFile(e.target.files?.[0] || null)}
                />
              </span>
            </label>

            <label className="flex flex-col gap-1.5">
              <span className="editorial-kicker">Passage Size</span>
              <select
                value={chunkSize}
                onChange={(e) => setChunkSize(Number(e.target.value))}
                className="px-3 py-2 rounded border border-line bg-canvas/50 text-xs text-ink font-mono"
              >
                <option value={250}>250 tokens</option>
                <option value={500}>500 tokens</option>
                <option value={1000}>1000 tokens</option>
              </select>
            </label>

            <label className="flex items-center gap-2 text-xs font-serif pt-5 cursor-pointer text-ink">
              <input
                type="checkbox"
                checked={includeLlm}
                onChange={(e) => setIncludeLlm(e.target.checked)}
                className="rounded border-line-strong text-accent"
              />
              <span>Also score LLM refusal &amp; citations ({llmProvider})</span>
            </label>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-4 pt-3 border-t border-line">
            <div className="flex flex-wrap gap-2">
              {ALL_RETRIEVERS.map((r) => {
                const active = selectedRetrievers.includes(r.id);
                return (
                  <button
                    key={r.id}
                    type="button"
                    onClick={() => toggleRetriever(r.id)}
                    aria-pressed={active}
                    className={`px-3 py-1.5 rounded text-xs font-medium border transition-colors ${
                      active
                        ? 'bg-accent-soft border-accent text-accent'
                        : 'bg-canvas/40 border-line text-muted hover:text-ink'
                    }`}
                  >
                    {r.label}
                  </button>
                );
              })}
            </div>

            <button
              type="button"
              onClick={handleRun}
              disabled={running}
              className="inline-flex items-center gap-2 px-4 py-2 rounded bg-accent hover:bg-accent-hover text-white text-xs uppercase tracking-[0.1em] font-semibold transition-colors disabled:opacity-50"
            >
              <Play className="w-3.5 h-3.5" aria-hidden="true" />
              {running ? 'Running…' : 'Run benchmark'}
            </button>
          </div>

          {error && (
            <div role="alert" className="text-xs px-3 py-2 rounded border border-red-300 dark:border-red-900 bg-red-50/80 dark:bg-red-950/40 text-red-900 dark:text-red-200">
              {error}
            </div>
          )}
        </section>

        {loading ? (
          <p className="font-serif italic text-sm text-muted">Loading recorded runs…</p>
        ) : runs.length === 0 ? (
          <div className="paper-sheet rounded p-12 text-center space-y-2">
            <BarChart3 className="w-7 h-7 mx-auto text-muted opacity-45" aria-hidden="true" />
            <h2 className="font-serif text-lg font-semibold text-ink">No measurements recorded yet</h2>
            <p className="font-serif text-sm text-muted max-w-md mx-auto leading-relaxed">
              Upload a CSV with columns <code className="font-mono text-xs">question,expected_file,expected_page,answerable</code> and run a benchmark to populate this table with real results.
            </p>
          </div>
        ) : (
          <>
            <section className="grid grid-cols-2 lg:grid-cols-5 gap-3">
              {[
                { label: 'Recall@5', value: fmtPct(latest?.metrics.recall_at_5) },
                { label: 'MRR', value: latest?.metrics.mrr?.toFixed(3) ?? '—' },
                { label: 'Refusal Acc', value: fmtPct(latest?.metrics.refusal_accuracy) },
                { label: 'Citation Acc', value: fmtPct(latest?.metrics.citation_accuracy) },
                {
                  label: 'p50 Latency',
                  value:
                    latest?.metrics.latency_retrieval_p50_ms !== null &&
                    latest?.metrics.latency_retrieval_p50_ms !== undefined
                      ? `${latest.metrics.latency_retrieval_p50_ms} ms`
                      : '—',
                },
              ].map((card) => (
                <div key={card.label} className="paper-sheet rounded p-4">
                  <p className="editorial-kicker">{card.label}</p>
                  <p className="text-2xl font-mono tabular-nums font-medium text-ink mt-1.5">
                    {card.value}
                  </p>
                </div>
              ))}
            </section>

            <section className="grid lg:grid-cols-2 gap-5">
              <div className="paper-sheet rounded p-5">
                <h2 className="editorial-kicker mb-4">Fig. 1 — Recall@5 &amp; MRR</h2>
                <div className="h-60">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={chartData}>
                      <CartesianGrid strokeDasharray="2 4" opacity={0.35} stroke="#B4A997" />
                      <XAxis dataKey="label" tick={{ fontSize: 11 }} />
                      <YAxis domain={[0, 1]} tick={{ fontSize: 11 }} />
                      <Tooltip />
                      <Legend />
                      <Bar dataKey="recall5" name="Recall@5" fill="#2D3A8C" radius={[2, 2, 0, 0]} />
                      <Bar dataKey="mrr" name="MRR" fill="#8C7E6A" radius={[2, 2, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>

              <div className="paper-sheet rounded p-5">
                <h2 className="editorial-kicker mb-4">Fig. 2 — Retrieval Latency p50 (ms)</h2>
                <div className="h-60">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={chartData}>
                      <CartesianGrid strokeDasharray="2 4" opacity={0.35} stroke="#B4A997" />
                      <XAxis dataKey="label" tick={{ fontSize: 11 }} />
                      <YAxis tick={{ fontSize: 11 }} />
                      <Tooltip />
                      <Bar dataKey="latencyMs" name="p50 ms" fill="#2D3A8C" radius={[2, 2, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>
            </section>

            <section className="paper-sheet rounded p-5">
              <h2 className="editorial-kicker mb-3">Table 1 — Recorded Evaluation Runs</h2>
              <div className="overflow-x-auto">
                <table className="w-full text-sm text-left booktabs-rule">
                  <thead className="border-b border-line text-[11px] uppercase tracking-wider text-muted font-sans">
                    <tr>
                      <th className="py-2.5 pr-3">Retriever</th>
                      <th className="py-2.5 px-3">Chunk</th>
                      <th className="py-2.5 px-3">Dataset</th>
                      <th className="py-2.5 px-3 font-mono text-right">R@5</th>
                      <th className="py-2.5 px-3 font-mono text-right">MRR</th>
                      <th className="py-2.5 px-3 font-mono text-right">Refusal</th>
                      <th className="py-2.5 px-3 font-mono text-right">Citation</th>
                      <th className="py-2.5 px-3 font-mono text-right">p50 ms</th>
                      <th className="py-2.5 pl-3 text-right">Actions</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-line/70 font-serif">
                    {runs.map((run) => (
                      <tr key={run.id} className="hover:bg-subtle/40">
                        <td className="py-2.5 pr-3 font-medium">{run.retriever_name}</td>
                        <td className="py-2.5 px-3 font-mono text-xs tabular-nums">{run.chunk_size_config}</td>
                        <td className="py-2.5 px-3 text-muted text-xs">{run.dataset_name}</td>
                        <td className="py-2.5 px-3 font-mono text-xs tabular-nums text-right">{fmtPct(run.metrics.recall_at_5)}</td>
                        <td className="py-2.5 px-3 font-mono text-xs tabular-nums text-right">{run.metrics.mrr?.toFixed(3) ?? '—'}</td>
                        <td className="py-2.5 px-3 font-mono text-xs tabular-nums text-right">{fmtPct(run.metrics.refusal_accuracy)}</td>
                        <td className="py-2.5 px-3 font-mono text-xs tabular-nums text-right">{fmtPct(run.metrics.citation_accuracy)}</td>
                        <td className="py-2.5 px-3 font-mono text-xs tabular-nums text-right">{run.metrics.latency_retrieval_p50_ms ?? '—'}</td>
                        <td className="py-2.5 pl-3 text-right space-x-2 font-sans whitespace-nowrap">
                          <button
                            type="button"
                            onClick={() => setExpandedRunId(expandedRunId === run.id ? null : run.id)}
                            className="text-xs text-accent hover:underline"
                          >
                            {expandedRunId === run.id ? 'Hide' : 'Audit'}
                          </button>
                          <button
                            type="button"
                            onClick={() => handleDelete(run.id)}
                            aria-label={`Delete run ${run.id}`}
                            className="text-muted hover:text-red-700 align-middle"
                          >
                            <Trash2 className="w-3.5 h-3.5 inline" />
                          </button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              {expandedRunId && (
                <div className="mt-4 pt-4 border-t border-line space-y-2">
                  <h3 className="editorial-kicker">Per-question audit log</h3>
                  {runs
                    .find((r) => r.id === expandedRunId)
                    ?.per_question.map((q, idx) => (
                      <div key={idx} className="p-3 rounded border border-line bg-canvas/40 text-xs space-y-1">
                        <p className="font-serif font-medium text-ink">{q.question}</p>
                        <p className="text-muted font-mono tabular-nums text-[11px]">
                          answerable={String(q.answerable)} · expected={q.expected_file || 'none'} p.{q.expected_page ?? '—'} · R@5={q.recall_at_5 ?? '—'} · RR={q.reciprocal_rank?.toFixed(2) ?? '—'} · {q.retrieval_latency_ms}ms
                        </p>
                      </div>
                    ))}
                </div>
              )}
            </section>
          </>
        )}
      </div>
    </main>
  );
}
