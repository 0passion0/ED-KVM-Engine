import type {
  AlgoV2BenchmarkReport,
  AnalogyDiagnostics,
  BenchmarkReport,
  ConcurrencyBenchmarkReport,
  EDKVMConfig,
  EDKVMMetrics,
  HardeningBenchmarkReport,
  HybridSemanticBenchmarkReport,
  PersistAction,
  PersistResponse,
  PrecisionBenchmarkReport,
  ProxyCompletionResult,
  QAEvalReport,
  QaEvalPresetResponse,
  QueryTrace,
  ScaleMemoryV4Report,
  ZeroShotBenchmarkReport,
} from '../types/edkvm';

/**
 * Typed HTTP error raised by the ED-KVM backend client.
 */
export class EdkvmApiError extends Error {
  readonly status: number;

  constructor(message: string, status: number) {
    super(message);
    this.name = 'EdkvmApiError';
    this.status = status;
  }
}

async function parseErrorMessage(res: Response, fallback: string): Promise<string> {
  try {
    const payload = (await res.json()) as {
      error?: string | { message?: string };
      message?: string;
    };
    if (typeof payload.error === 'string' && payload.error) return payload.error;
    if (payload.error && typeof payload.error === 'object' && payload.error.message) {
      return payload.error.message;
    }
    if (payload.message) return payload.message;
  } catch {
    // Ignore non-JSON error payloads and fall back cleanly.
  }
  return fallback;
}

async function requestJson<T>(url: string, init?: RequestInit, fallbackError = '请求失败'): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    const message = await parseErrorMessage(res, fallbackError);
    throw new EdkvmApiError(message, res.status);
  }
  return (await res.json()) as T;
}

/**
 * Unified API gateway client communicating exclusively with the Rust ED-KVM backend.
 */
export const edkvmApi = {
  getMetrics(): Promise<EDKVMMetrics> {
    return requestJson<EDKVMMetrics>('/v1/edkvm/metrics', undefined, '获取指标失败');
  },

  async getTraces(limit = 30): Promise<QueryTrace[]> {
    const data = await requestJson<{ traces: QueryTrace[] }>(
      `/v1/edkvm/traces?limit=${limit}`,
      undefined,
      '获取请求轨迹失败'
    );
    return data.traces;
  },

  async getLatestBenchmark(): Promise<BenchmarkReport | null> {
    const data = await requestJson<{ report: BenchmarkReport | null }>(
      '/v1/edkvm/benchmark/latest',
      undefined,
      '获取最近基准结果失败'
    );
    return data.report;
  },

  runQuery(
    query: string,
    syncBackground = true,
    scope?: { tenantId?: string; userId?: string; systemPrompt?: string }
  ): Promise<{ trace: QueryTrace; metrics: EDKVMMetrics }> {
    return requestJson<{ trace: QueryTrace; metrics: EDKVMMetrics }>(
      '/v1/edkvm/query',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          query,
          syncBackground,
          ...(scope?.tenantId?.trim() ? { tenantId: scope.tenantId.trim() } : {}),
          ...(scope?.userId?.trim() ? { userId: scope.userId.trim() } : {}),
          ...(scope?.systemPrompt?.trim() ? { systemPrompt: scope.systemPrompt.trim() } : {}),
        }),
      },
      '查询执行失败'
    );
  },

  runAdversarialBenchmark(): Promise<BenchmarkReport> {
    return requestJson<BenchmarkReport>(
      '/v1/edkvm/benchmark',
      { method: 'POST' },
      '64 条对抗基准评测失败'
    );
  },

  runPrecisionBenchmark(): Promise<PrecisionBenchmarkReport> {
    return requestJson<PrecisionBenchmarkReport>(
      '/v1/edkvm/precision-benchmark',
      { method: 'POST' },
      '100 题精准率压测执行失败'
    );
  },

  runHardeningBenchmark(): Promise<HardeningBenchmarkReport> {
    return requestJson<HardeningBenchmarkReport>(
      '/v1/edkvm/hardening-benchmark',
      { method: 'POST' },
      '安全隔离与 Agent 专项实测执行失败'
    );
  },

  runV2AlgoBenchmark(): Promise<AlgoV2BenchmarkReport> {
    return requestJson<AlgoV2BenchmarkReport>(
      '/v1/edkvm/v2-algo-benchmark',
      { method: 'POST' },
      'v2 高维算法实测执行失败'
    );
  },

  runZeroShotBenchmark(): Promise<ZeroShotBenchmarkReport> {
    return requestJson<ZeroShotBenchmarkReport>(
      '/v1/edkvm/zero-shot-benchmark',
      { method: 'POST' },
      '零样本神经符号与在线蒸馏实测执行失败'
    );
  },

  runV4ScaleBenchmark(): Promise<ScaleMemoryV4Report> {
    return requestJson<ScaleMemoryV4Report>(
      '/v1/edkvm/v4-scale-benchmark',
      { method: 'POST' },
      'v4 嵌套记忆/OGP 与 LSH-HNSW/WAL 实测执行失败'
    );
  },

  runConcurrencyBenchmark(): Promise<ConcurrencyBenchmarkReport> {
    return requestJson<ConcurrencyBenchmarkReport>(
      '/v1/edkvm/concurrency-benchmark',
      { method: 'POST' },
      'v5 并发锁解耦实测执行失败'
    );
  },

  runHybridSemanticBenchmark(): Promise<HybridSemanticBenchmarkReport> {
    return requestJson<HybridSemanticBenchmarkReport>(
      '/v1/edkvm/hybrid-semantic-benchmark',
      { method: 'POST' },
      'v6 混合语义编码实测执行失败'
    );
  },

  getQaPreset(): Promise<QaEvalPresetResponse> {
    return requestJson<QaEvalPresetResponse>(
      '/v1/edkvm/qa-eval/preset',
      undefined,
      '加载预设 QA 样本失败'
    );
  },

  runQaEval(params: {
    qa_list: Array<Record<string, unknown>>;
    question_list: Array<Record<string, unknown> | string>;
    preWarmCrc: boolean;
    cosineThreshold: number;
  }): Promise<QAEvalReport> {
    return requestJson<QAEvalReport>(
      '/v1/edkvm/qa-eval',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(params),
      },
      'QA 泛化实测执行失败'
    );
  },

  runAnalogyDiagnostics(queryA: string, queryB: string): Promise<AnalogyDiagnostics> {
    return requestJson<AnalogyDiagnostics>(
      '/v1/edkvm/analogy',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ queryA, queryB }),
      },
      'FHRR 全息代数对比失败'
    );
  },

  getConfig(): Promise<EDKVMConfig> {
    return requestJson<EDKVMConfig>('/v1/edkvm/config', undefined, '读取配置失败');
  },

  updateConfig(config: Partial<EDKVMConfig>): Promise<{ config: EDKVMConfig; metrics: EDKVMMetrics }> {
    return requestJson<{ config: EDKVMConfig; metrics: EDKVMMetrics }>(
      '/v1/edkvm/config',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(config),
      },
      '保存配置失败'
    );
  },

  persist(action: PersistAction): Promise<PersistResponse> {
    return requestJson<PersistResponse>(
      '/v1/edkvm/persist',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ action }),
      },
      '持久化操作失败'
    );
  },

  async testOpenAiProxy(query: string): Promise<ProxyCompletionResult> {
    const res = await fetch('/v1/chat/completions', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        model: 'edkvm-manifold-proxy',
        messages: [{ role: 'user', content: query }],
      }),
    });
    const body = await res.json();
    if (!res.ok) {
      throw new EdkvmApiError(
        typeof (body as { error?: { message?: string } })?.error?.message === 'string'
          ? (body as { error: { message: string } }).error.message
          : 'OpenAI 代理测试失败',
        res.status
      );
    }
    return {
      status: res.status,
      routeHeader: res.headers.get('X-EDKVM-Route'),
      riskHeader: res.headers.get('X-EDKVM-Risk'),
      lambdaHeader: res.headers.get('X-EDKVM-Lambda'),
      tokensSavedHeader: res.headers.get('X-EDKVM-Tokens-Saved'),
      namespaceHeader: res.headers.get('X-EDKVM-Namespace'),
      guardHeader: res.headers.get('X-EDKVM-Guard'),
      writebackHeader: res.headers.get('X-EDKVM-Writeback'),
      body,
    };
  },
};
