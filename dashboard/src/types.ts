export type TimeWindow = '15m' | 'today' | '24h' | '7d' | 'all';

export interface SqliteDbMeta {
  path: string;
  exists: boolean;
  sizeBytes: number;
  tableExists: boolean;
  rowCount: number;
  journalMode: string;
}

export interface DiscoveredDb {
  path: string;
  label: string;
  exists: boolean;
  sizeBytes: number;
  mtimeMs: number;
  isPrimary: boolean;
  isDemo: boolean;
}

export interface OverviewSummary {
  totalRequests: number;
  successRequests: number;
  errorRequests: number;
  directHits: number;
  partialHits: number;
  bypassCount: number;
  missCount: number;
  singleflightCount: number;
  rerankerCount: number;
  decontextualizedCount: number;
  failOpenCount: number;
  roiBypassCount: number;
  writebackSkippedCount: number;
  hitRatePct: number;
  tokenHitRatePct: number;
  promptTokens: number;
  completionTokens: number;
  cachedTokens: number;
  outputTokensSaved: number;
  upstreamPromptTokens: number;
  upstreamOutputTokens: number;
  pathBAnchorTokens: number;
  totalTokens: number;
  avgLatencyMs: number;
  p50LatencyMs: number;
  p95LatencyMs: number;
  avgTtftMs: number;
  p95TtftMs: number;
  avgSimilarity: number;
  avgRerankerScore: number;
  avgRiskScore: number;
  avgLambdaT: number;
  totalCostUsd: number;
  totalSavingsUsd: number;
  netSavingsPct: number;
}

export interface TimelineBucket {
  bucketMs: number;
  requests: number;
  directHits: number;
  partialHits: number;
  oracleMisses: number;
  errors: number;
  totalTokens: number;
  savedTokens: number;
  costUsd: number;
  savingsUsd: number;
  avgLatencyMs: number;
}

export interface RadialSlice {
  slice: number;
  requests: number;
  totalTokens: number;
  savedTokens: number;
  hitRatio: number;
}

export interface ModelBreakdown {
  model: string;
  requests: number;
  totalTokens: number;
  promptTokens: number;
  completionTokens: number;
  savedTokens: number;
  costUsd: number;
  savingsUsd: number;
  hitRequests: number;
  hitRatePct: number;
  avgTtftMs: number;
  avgLatencyMs: number;
}

export interface EntityBreakdown {
  account?: string;
  tenantId?: string;
  requests: number;
  totalTokens: number;
  savedTokens: number;
  costUsd: number;
  savingsUsd: number;
  hitRequests: number;
  hitRatePct: number;
}

export interface RouteBreakdown {
  route: string;
  cacheTier: string;
  decisionStage: string;
  requests: number;
  totalTokens: number;
  savingsUsd: number;
}

export interface ScatterPoint {
  id: number;
  createdAtMs: number;
  model: string;
  route: string;
  cacheTier: string;
  decisionStage: string;
  latencyMs: number;
  ttftMs: number;
  similarityScore: number;
  rerankerScore: number | null;
  riskScore: number;
  lambdaT: number;
  totalTokens: number;
  cachedTokens: number;
}

export interface OverviewResponse {
  meta: SqliteDbMeta;
  databases: DiscoveredDb[];
  window: TimeWindow;
  summary: OverviewSummary;
  timeline: TimelineBucket[];
  radialSlices: RadialSlice[];
  models: ModelBreakdown[];
  accounts: EntityBreakdown[];
  tenants: EntityBreakdown[];
  routeBreakdown: RouteBreakdown[];
  scatterPoints: ScatterPoint[];
}

export interface RequestLog {
  id: number;
  requestId: string;
  createdAtMs: number;
  method: string;
  endpoint: string;
  protocol: string;
  statusCode: number;
  stream: number;
  requestedModel: string;
  realModel: string;
  account: string;
  tenantId: string;
  userId: string;
  namespace: string;
  promptTokens: number;
  completionTokens: number;
  cachedTokens: number;
  outputTokensSaved: number;
  upstreamPromptTokens: number;
  upstreamOutputTokens: number;
  pathBAnchorTokens: number;
  totalTokens: number;
  latencyMs: number;
  ttftMs: number;
  route: string;
  cacheTier: string;
  decisionStage: string;
  guardReason: string;
  writebackSkipped: number;
  wasPartialHit: number;
  wasCoalesced: number;
  wasDecontextualized: number;
  failOpenTriggered: number;
  roiGateBypassed: number;
  rerankerTriggered: number;
  rerankerScore: number | null;
  similarityScore: number;
  riskScore: number;
  lambdaT: number;
  dagNodeCount: number;
  dagCachedNodes: number;
  dagMissNodes: number;
  dagDecision: string | null;
  finishReason: string | null;
  errorMessage: string | null;
  estimatedCostUsd: number;
  estimatedSavingsUsd: number;
  hasRequestBody?: number;
  hasResponseBody?: number;
  requestBody?: string | null;
  responseBody?: string | null;
}

export interface LogsResponse {
  meta: SqliteDbMeta;
  total: number;
  rows: RequestLog[];
}

export interface LogDetailResponse {
  meta: SqliteDbMeta;
  row: RequestLog;
}

export interface SqlQueryResult {
  columns: string[];
  rows: Record<string, unknown>[];
  rowCount: number;
  returnedCount: number;
  truncated: boolean;
  durationMs: number;
}

export interface EnvConfigResponse {
  hasDotEnv: boolean;
  envPath: string;
  values: Record<string, string>;
  db: SqliteDbMeta;
  databases: DiscoveredDb[];
  saved?: boolean;
}

export interface EndpointProbeItem {
  name: string;
  url: string;
  ok: boolean;
  status: number;
  latencyMs: number;
  detail: string;
}

export interface ProbeResponse {
  checkedAtMs: number;
  embedding: EndpointProbeItem;
  reranker: EndpointProbeItem;
  backend: EndpointProbeItem;
  rustAdminStats: Record<string, unknown> | null;
}
