import type {
  EnvConfigResponse,
  LogDetailResponse,
  LogsResponse,
  OverviewResponse,
  ProbeResponse,
  SqlQueryResult,
  TimeWindow,
} from '../types';

async function apiJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    ...init,
    headers: {
      'Content-Type': 'application/json',
      ...(init?.headers || {}),
    },
  });
  const text = await res.text();
  const payload = text ? JSON.parse(text) : {};
  if (!res.ok) {
    throw new Error(payload?.error || `HTTP ${res.status}`);
  }
  return payload as T;
}

export function fetchOverview(windowName: TimeWindow, dbPath?: string): Promise<OverviewResponse> {
  const qs = new URLSearchParams({ window: windowName });
  if (dbPath) qs.set('dbPath', dbPath);
  return apiJson<OverviewResponse>(`/api/overview?${qs.toString()}`);
}

export function fetchLogs(params: {
  limit?: number;
  offset?: number;
  window?: TimeWindow;
  search?: string;
  route?: string;
  tier?: string;
  status?: string;
  dbPath?: string;
}): Promise<LogsResponse> {
  const qs = new URLSearchParams();
  if (params.limit != null) qs.set('limit', String(params.limit));
  if (params.offset != null) qs.set('offset', String(params.offset));
  if (params.window) qs.set('window', params.window);
  if (params.search) qs.set('search', params.search);
  if (params.route) qs.set('route', params.route);
  if (params.tier) qs.set('tier', params.tier);
  if (params.status) qs.set('status', params.status);
  if (params.dbPath) qs.set('dbPath', params.dbPath);
  return apiJson<LogsResponse>(`/api/logs?${qs.toString()}`);
}

export function fetchLogDetail(id: number, dbPath?: string): Promise<LogDetailResponse> {
  const qs = new URLSearchParams({ id: String(id) });
  if (dbPath) qs.set('dbPath', dbPath);
  return apiJson<LogDetailResponse>(`/api/log-detail?${qs.toString()}`);
}

export function executeSql(sql: string, dbPath?: string): Promise<SqlQueryResult> {
  return apiJson<SqlQueryResult>('/api/sql', {
    method: 'POST',
    body: JSON.stringify({ sql, dbPath }),
  });
}

export function fetchConfig(dbPath?: string): Promise<EnvConfigResponse> {
  const qs = new URLSearchParams();
  if (dbPath) qs.set('dbPath', dbPath);
  return apiJson<EnvConfigResponse>(`/api/config${qs.toString() ? `?${qs.toString()}` : ''}`);
}

export function saveConfig(values: Record<string, string>): Promise<EnvConfigResponse> {
  return apiJson<EnvConfigResponse>('/api/config', {
    method: 'POST',
    body: JSON.stringify({ values }),
  });
}

export function probeEndpoints(body?: {
  embeddingBaseUrl?: string;
  rerankerBaseUrl?: string;
  backendAddr?: string;
}): Promise<ProbeResponse> {
  return apiJson<ProbeResponse>('/api/probe', {
    method: 'POST',
    body: JSON.stringify(body || {}),
  });
}

export function initDatabaseSchema(dbPath?: string): Promise<{ created: boolean }> {
  return apiJson('/api/db/init', {
    method: 'POST',
    body: JSON.stringify({ dbPath }),
  });
}

export function createDemoDatabase(): Promise<{ created: boolean; demoPath: string }> {
  return apiJson('/api/db/create-demo', {
    method: 'POST',
    body: JSON.stringify({}),
  });
}
