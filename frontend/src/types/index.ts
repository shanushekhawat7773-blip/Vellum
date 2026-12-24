export type RetrieverName = 'bm25' | 'dense' | 'hybrid_rrf' | 'hybrid_rerank';
export type LLMProvider = 'gemini' | 'ollama';

export interface User {
  id: string;
  email: string;
  created_at: string;
}

export interface HealthInfo {
  status: string;
  version: string;
  llm_provider: LLMProvider;
  llm_model: string;
  is_external_llm: boolean;
  gemini_configured: boolean;
  ollama_model: string;
  embedding_model: string;
  reranker_model: string;
  retrievers: RetrieverName[];
  max_upload_mb: number;
  max_pdf_pages: number;
  default_chunk_size: number;
}

export interface DocumentItem {
  id: string;
  filename: string;
  size_bytes: number;
  page_count: number;
  status: 'ready' | 'scanned_no_text' | 'error' | string;
  error_message: string | null;
  chunk_size_config: number | null;
  total_chunks: number;
  truncated_chunks: number;
  warnings: string[];
  vector_indexed: boolean;
  created_at: string;
}

export interface SourceChunk {
  marker_id: number;
  chunk_id: string;
  doc_id: string;
  filename: string;
  page_number: number;
  char_start: number;
  char_end: number;
  text: string;
  score: number;
  retriever_name: string;
}

export interface VerifiedCitation {
  marker_id: number;
  chunk_id: string;
  doc_id: string;
  filename: string;
  page_number: number;
  char_start: number;
  char_end: number;
  quote: string;
  score: number;
}

export interface ChatMessage {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  citations: VerifiedCitation[];
  sources?: SourceChunk[];
  retriever_name?: string;
  llm_provider?: string;
  latency_ms?: number;
  refused?: boolean;
  streaming?: boolean;
}

export interface PageContent {
  doc_id: string;
  filename: string;
  page_number: number;
  page_count: number;
  text: string;
}

export interface EvaluationMetrics {
  total_questions: number;
  answerable_count: number;
  unanswerable_count: number;
  recall_at_5: number | null;
  mrr: number | null;
  correct_refusal_rate: number | null;
  false_refusal_rate: number | null;
  refusal_accuracy: number | null;
  citation_accuracy: number | null;
  latency_retrieval_p50_ms: number | null;
  latency_retrieval_p95_ms: number | null;
  latency_total_p50_ms: number | null;
}

export interface EvalQuestionResult {
  question: string;
  answerable: boolean;
  expected_file: string;
  expected_page: number | null;
  recall_at_5: number | null;
  reciprocal_rank: number | null;
  refused: boolean | null;
  citation_hit: number | null;
  retrieval_latency_ms: number;
  total_latency_ms: number | null;
  retrieved: { filename: string; page_number: number; score: number }[];
}

export interface EvalRun {
  id: string;
  dataset_name: string;
  retriever_name: string;
  chunk_size_config: number;
  metrics: EvaluationMetrics;
  per_question: EvalQuestionResult[];
  created_at: string;
}
