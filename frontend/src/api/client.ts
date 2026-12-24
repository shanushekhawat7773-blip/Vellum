import type {
  DocumentItem,
  EvalRun,
  HealthInfo,
  LLMProvider,
  PageContent,
  RetrieverName,
  SourceChunk,
  User,
  VerifiedCitation,
} from '../types';

export class ApiError extends Error {
  status: number;
  constructor(message: string, status: number) {
    super(message);
    this.status = status;
  }
}

async function request<T>(url: string, options: RequestInit = {}): Promise<T> {
  const res = await fetch(url, {
    credentials: 'include',
    ...options,
  });

  if (res.status === 204) {
    return undefined as T;
  }

  const contentType = res.headers.get('content-type') || '';
  const data = contentType.includes('application/json') ? await res.json() : await res.text();

  if (!res.ok) {
    const message =
      typeof data === 'object' && data && 'detail' in data
        ? String((data as { detail: unknown }).detail)
        : `Request failed with status ${res.status}`;
    throw new ApiError(message, res.status);
  }
  return data as T;
}

export const api = {
  health: () => request<HealthInfo>('/api/health'),

  me: () => request<User>('/api/auth/me'),

  register: (email: string, password: string) =>
    request<User>('/api/auth/register', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ email, password }),
    }),

  login: (email: string, password: string) =>
    request<User>('/api/auth/login', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ email, password }),
    }),

  logout: () => request<void>('/api/auth/logout', { method: 'POST' }),

  listDocuments: () => request<DocumentItem[]>('/api/documents'),

  deleteDocument: (docId: string) =>
    request<void>(`/api/documents/${encodeURIComponent(docId)}`, { method: 'DELETE' }),

  getPage: (docId: string, pageNumber: number) =>
    request<PageContent>(`/api/documents/${encodeURIComponent(docId)}/pages/${pageNumber}`),

  pageImageUrl: (docId: string, pageNumber: number) =>
    `/api/documents/${encodeURIComponent(docId)}/pages/${pageNumber}/image`,

  uploadDocumentWithProgress: (
    file: File,
    chunkSize: number,
    onProgress: (percent: number) => void,
  ): Promise<DocumentItem> =>
    new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      xhr.open('POST', '/api/documents/upload');
      xhr.withCredentials = true;

      xhr.upload.onprogress = (event) => {
        if (event.lengthComputable) {
          onProgress(Math.round((event.loaded / event.total) * 100));
        }
      };

      xhr.onload = () => {
        let payload: unknown = null;
        try {
          payload = JSON.parse(xhr.responseText);
        } catch {
          payload = null;
        }
        if (xhr.status >= 200 && xhr.status < 300) {
          resolve(payload as DocumentItem);
        } else {
          const detail =
            payload && typeof payload === 'object' && 'detail' in payload
              ? String((payload as { detail: unknown }).detail)
              : `Upload failed (${xhr.status})`;
          reject(new ApiError(detail, xhr.status));
        }
      };

      xhr.onerror = () => reject(new ApiError('Network error while uploading PDF.', 0));

      const formData = new FormData();
      formData.append('file', file);
      formData.append('chunk_size', String(chunkSize));
      xhr.send(formData);
    }),

  listEvalRuns: () => request<EvalRun[]>('/api/evaluation/runs'),

  deleteEvalRun: (runId: string) =>
    request<void>(`/api/evaluation/runs/${encodeURIComponent(runId)}`, { method: 'DELETE' }),

  runEvaluation: (
    file: File,
    retrievers: RetrieverName[],
    chunkSize: number,
    includeLlm: boolean,
    llmProvider: LLMProvider,
  ) => {
    const formData = new FormData();
    formData.append('file', file);
    formData.append('retrievers', retrievers.join(','));
    formData.append('chunk_size', String(chunkSize));
    formData.append('include_llm', String(includeLlm));
    formData.append('llm_provider', llmProvider);
    return request<EvalRun[]>('/api/evaluation/run', {
      method: 'POST',
      body: formData,
    });
  },
};

export interface StreamCallbacks {
  onMeta?: (meta: { conversation_id: string; retriever: string; llm_provider: string; is_external_llm: boolean }) => void;
  onSources?: (sources: SourceChunk[], retrievalLatencyMs: number) => void;
  onToken?: (text: string) => void;
  onDone?: (payload: {
    answer: string;
    refused: boolean;
    citations: VerifiedCitation[];
    invalid_citations: number[];
    latency_ms: number;
  }) => void;
  onError?: (message: string) => void;
}

export async function streamChat(
  params: {
    question: string;
    conversationId?: string | null;
    retriever: RetrieverName;
    chunkSize: number;
    llmProvider: LLMProvider;
  },
  callbacks: StreamCallbacks,
): Promise<void> {
  const res = await fetch('/api/chat/stream', {
    method: 'POST',
    credentials: 'include',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      question: params.question,
      conversation_id: params.conversationId || null,
      retriever: params.retriever,
      chunk_size: params.chunkSize,
      top_k: 5,
      llm_provider: params.llmProvider,
    }),
  });

  if (!res.ok || !res.body) {
    let msg = `Chat request failed (${res.status})`;
    try {
      const err = await res.json();
      if (err?.detail) msg = String(err.detail);
    } catch {
      /* ignore parse errors */
    }
    callbacks.onError?.(msg);
    return;
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    const blocks = buffer.split('\n\n');
    buffer = blocks.pop() || '';

    for (const block of blocks) {
      let eventName = '';
      let dataLine = '';
      for (const line of block.split('\n')) {
        if (line.startsWith('event: ')) eventName = line.slice(7).trim();
        else if (line.startsWith('data: ')) dataLine = line.slice(6);
      }
      if (!eventName || !dataLine) continue;

      try {
        const payload = JSON.parse(dataLine);
        if (eventName === 'meta') callbacks.onMeta?.(payload);
        else if (eventName === 'sources') callbacks.onSources?.(payload.sources, payload.retrieval_latency_ms);
        else if (eventName === 'token') callbacks.onToken?.(payload.text);
        else if (eventName === 'done') callbacks.onDone?.(payload);
        else if (eventName === 'error') callbacks.onError?.(payload.message);
      } catch {
        /* ignore malformed SSE chunk */
      }
    }
  }
}
