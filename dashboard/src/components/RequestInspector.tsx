import { useEffect, useMemo, useState } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import {
  ArrowDownLeft,
  ArrowUpRight,
  Check,
  ChevronLeft,
  ChevronRight,
  Code2,
  Copy,
  Download,
  Eye,
  FileText,
  Filter,
  Loader2,
  Search,
  Wrench,
  X,
} from 'lucide-react';
import { fetchLogDetail, fetchLogs } from '../lib/api';
import { formatCompactNumber, formatDateTime, formatDurationMs, formatTimeShort, formatUsd } from '../lib/format';
import { parseRequestPayload, parseResponsePayload } from '../lib/payloadPreview';
import type { RequestLog, TimeWindow } from '../types';

interface RequestInspectorProps {
  windowName: TimeWindow;
  dbPath?: string;
  refreshToken: number;
}

type BodyFilterTab = 'both' | 'request' | 'response';
type BodyViewMode = 'structured' | 'json';

function roleBadgeClass(role: string): string {
  switch (role) {
    case 'system':
      return 'bg-amber-500/15 text-amber-700 dark:text-amber-300 border-amber-500/25';
    case 'user':
      return 'bg-cyan-500/15 text-cyan-700 dark:text-cyan-300 border-cyan-500/25';
    case 'assistant':
      return 'bg-emerald-500/15 text-emerald-700 dark:text-emerald-300 border-emerald-500/25';
    case 'tool':
      return 'bg-violet-500/15 text-violet-700 dark:text-violet-300 border-violet-500/25';
    default:
      return 'bg-slate-500/15 text-slate-600 dark:text-slate-300 border-slate-500/25';
  }
}

export function RequestInspector({ windowName, dbPath, refreshToken }: RequestInspectorProps) {
  const [rows, setRows] = useState<RequestLog[]>([]);
  const [total, setTotal] = useState(0);
  const [page, setPage] = useState(0);
  const [search, setSearch] = useState('');
  const [route, setRoute] = useState('ALL');
  const [tier, setTier] = useState('ALL');
  const [status, setStatus] = useState('ALL');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [selected, setSelected] = useState<RequestLog | null>(null);

  const [detailRow, setDetailRow] = useState<RequestLog | null>(null);
  const [detailLoading, setDetailLoading] = useState(false);
  const [detailError, setDetailError] = useState<string | null>(null);
  const [bodyTab, setBodyTab] = useState<BodyFilterTab>('both');
  const [reqViewMode, setReqViewMode] = useState<BodyViewMode>('structured');
  const [respViewMode, setRespViewMode] = useState<BodyViewMode>('structured');
  const [copiedKey, setCopiedKey] = useState<string | null>(null);

  const pageSize = 25;

  useEffect(() => {
    let active = true;
    setLoading(true);
    setError(null);
    fetchLogs({
      limit: pageSize,
      offset: page * pageSize,
      window: windowName,
      search: search.trim() || undefined,
      route,
      tier,
      status,
      dbPath,
    })
      .then((res) => {
        if (!active) return;
        setRows(res.rows);
        setTotal(res.total);
      })
      .catch((err) => {
        if (!active) return;
        setError(err instanceof Error ? err.message : String(err));
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [page, windowName, search, route, tier, status, dbPath, refreshToken]);

  useEffect(() => {
    if (!selected) {
      setDetailRow(null);
      setDetailLoading(false);
      setDetailError(null);
      return;
    }

    let active = true;
    setDetailRow(null);
    setDetailLoading(true);
    setDetailError(null);

    fetchLogDetail(selected.id, dbPath)
      .then((res) => {
        if (!active) return;
        if (res.row) {
          setDetailRow(res.row);
        }
      })
      .catch((err) => {
        if (!active) return;
        setDetailError(err instanceof Error ? err.message : String(err));
      })
      .finally(() => {
        if (active) setDetailLoading(false);
      });

    return () => {
      active = false;
    };
  }, [selected, dbPath]);

  useEffect(() => {
    if (!selected) return;
    function onKeyDown(e: KeyboardEvent) {
      if (e.key === 'Escape') {
        setSelected(null);
      }
    }
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [selected]);

  const activeRecord = detailRow && selected && detailRow.id === selected.id ? detailRow : selected;
  const parsedReq = useMemo(
    () => parseRequestPayload(activeRecord?.requestBody),
    [activeRecord?.requestBody],
  );
  const parsedResp = useMemo(
    () => parseResponsePayload(activeRecord?.responseBody),
    [activeRecord?.responseBody],
  );

  const totalPages = Math.max(1, Math.ceil(total / pageSize));

  function exportJson() {
    const blob = new Blob([JSON.stringify(rows, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `edkvm-logs-page-${page + 1}.json`;
    a.click();
    URL.revokeObjectURL(url);
  }

  async function copyPayload(key: string, text: string) {
    if (!text) return;
    try {
      await navigator.clipboard.writeText(text);
      setCopiedKey(key);
      window.setTimeout(() => {
        setCopiedKey((prev) => (prev === key ? null : prev));
      }, 1500);
    } catch {
      // Clipboard API unavailable in insecure context
    }
  }

  return (
    <div className="space-y-4">
      {/* Filter Bar */}
      <div className="glass-card rounded-2xl p-4 flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2.5 flex-1 min-w-[260px]">
          <div className="relative flex-1 min-w-[220px] max-w-md">
            <Search className="w-4 h-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
            <input
              value={search}
              onChange={(e) => {
                setPage(0);
                setSearch(e.target.value);
              }}
              placeholder="搜索 request_id / 模型 / 账号 / 租户 / 决策阶段..."
              className="w-full pl-9 pr-3 py-2 rounded-xl text-xs bg-slate-500/10 border border-slate-500/20 focus:border-cyan-400/50 focus:outline-none"
            />
          </div>

          <div className="flex items-center gap-1.5 text-xs">
            <Filter className="w-3.5 h-3.5 text-slate-400" />
            <select
              value={route}
              onChange={(e) => {
                setPage(0);
                setRoute(e.target.value);
              }}
              className="px-2.5 py-2 rounded-xl bg-slate-900/70 dark:bg-slate-900/80 border border-slate-500/20 text-xs focus:outline-none"
            >
              <option value="ALL">全部路由 Route</option>
              <option value="LOCAL_DIRECT">LOCAL_DIRECT (直接命中)</option>
              <option value="SURGICAL_PATCH">SURGICAL_PATCH (部分/DAG)</option>
              <option value="FULL_ORACLE">FULL_ORACLE (回源/绕过)</option>
              <option value="ERROR">ERROR (异常)</option>
            </select>

            <select
              value={tier}
              onChange={(e) => {
                setPage(0);
                setTier(e.target.value);
              }}
              className="px-2.5 py-2 rounded-xl bg-slate-900/70 dark:bg-slate-900/80 border border-slate-500/20 text-xs focus:outline-none"
            >
              <option value="ALL">全部 Tier</option>
              <option value="L2_GLOBAL_SHARED">L2_GLOBAL_SHARED</option>
              <option value="L1_PRIVATE">L1_PRIVATE</option>
              <option value="BYPASS">BYPASS</option>
            </select>

            <select
              value={status}
              onChange={(e) => {
                setPage(0);
                setStatus(e.target.value);
              }}
              className="px-2.5 py-2 rounded-xl bg-slate-900/70 dark:bg-slate-900/80 border border-slate-500/20 text-xs focus:outline-none"
            >
              <option value="ALL">全部状态</option>
              <option value="2xx">仅 2xx 成功</option>
              <option value="err">仅异常 4xx/5xx</option>
            </select>
          </div>
        </div>

        <div className="flex items-center gap-2 text-xs">
          <span className="text-slate-400 font-mono">共 {total.toLocaleString()} 条</span>
          <button
            onClick={exportJson}
            disabled={rows.length === 0}
            className="px-3 py-2 rounded-xl bg-slate-500/10 hover:bg-slate-500/20 border border-slate-500/20 flex items-center gap-1.5 transition cursor-pointer disabled:opacity-40"
          >
            <Download className="w-3.5 h-3.5" />
            导出当前页
          </button>
        </div>
      </div>

      {error && (
        <div className="rounded-xl p-3 bg-rose-500/15 border border-rose-500/30 text-xs text-rose-300">{error}</div>
      )}

      {/* Request Audit Table */}
      <div className="glass-card rounded-3xl overflow-hidden">
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-500/15 text-slate-400 bg-slate-500/5">
                <th className="py-3 px-4 font-medium">状态</th>
                <th className="py-3 px-3 font-medium">端点 / 协议</th>
                <th className="py-3 px-3 font-medium">模型 (请求 / 真实)</th>
                <th className="py-3 px-3 font-medium">账号 / 租户</th>
                <th className="py-3 px-3 font-medium">Token 消耗</th>
                <th className="py-3 px-3 font-medium">路由 & 语义遥测</th>
                <th className="py-3 px-3 font-medium text-right">耗时 / 首字</th>
                <th className="py-3 px-4 font-medium text-right">时间 / 报文</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-500/10">
              {rows.map((r) => {
                const ok = r.statusCode < 400 && r.route !== 'ERROR';
                const cachedTotal = r.cachedTokens + r.outputTokensSaved;
                const hasPayloads = r.hasRequestBody === 1 || r.hasResponseBody === 1;
                return (
                  <tr
                    key={r.id}
                    onClick={() => setSelected(r)}
                    className="hover:bg-cyan-500/5 transition cursor-pointer group"
                  >
                    <td className="py-3 px-4 whitespace-nowrap">
                      <span
                        className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg font-mono text-[11px] font-semibold border ${
                          ok
                            ? 'bg-emerald-500/15 text-emerald-400 border-emerald-500/25'
                            : 'bg-rose-500/15 text-rose-400 border-rose-500/25'
                        }`}
                      >
                        <span className={`h-1.5 w-1.5 rounded-full ${ok ? 'bg-emerald-400' : 'bg-rose-400'}`} />
                        {r.statusCode}
                      </span>
                    </td>

                    <td className="py-3 px-3 whitespace-nowrap">
                      <div className="flex items-center gap-1.5">
                        <span className="px-1.5 py-0.5 rounded bg-slate-500/15 text-[10px] font-mono font-semibold">
                          {r.method}
                        </span>
                        <span className="px-1.5 py-0.5 rounded bg-emerald-500/10 text-emerald-400 border border-emerald-500/20 text-[10px] font-semibold">
                          {r.protocol}
                        </span>
                      </div>
                      <div className="font-mono text-[11px] text-slate-400 mt-1">{r.endpoint}</div>
                    </td>

                    <td className="py-3 px-3">
                      <div className="text-[11px] font-mono">
                        <span className="text-slate-400">请求: </span>
                        <span className="font-semibold">{r.requestedModel}</span>
                      </div>
                      <div className="text-[11px] font-mono text-slate-400">
                        真实: <span className="text-slate-300">{r.realModel}</span>
                      </div>
                    </td>

                    <td className="py-3 px-3">
                      <div className="font-mono text-[11px] font-medium">{r.account}</div>
                      <div className="font-mono text-[10px] text-slate-400">{r.tenantId}</div>
                    </td>

                    <td className="py-3 px-3 font-mono whitespace-nowrap">
                      <div className="text-[11px]">
                        入: <span className="font-semibold">{formatCompactNumber(r.promptTokens)}</span>{' '}
                        <span className="text-slate-500">|</span> 出:{' '}
                        <span className="font-semibold">{formatCompactNumber(r.completionTokens)}</span>
                      </div>
                      <div className="text-[11px] mt-0.5 flex items-center gap-2">
                        <span className={cachedTotal > 0 ? 'text-emerald-400 font-semibold' : 'text-slate-500'}>
                          缓: {formatCompactNumber(cachedTotal)}
                        </span>
                        {r.estimatedSavingsUsd > 0 && (
                          <span className="text-emerald-400 text-[10px]">+{formatUsd(r.estimatedSavingsUsd)}</span>
                        )}
                      </div>
                    </td>

                    <td className="py-3 px-3">
                      <div className="flex flex-wrap items-center gap-1">
                        <span
                          className={`px-2 py-0.5 rounded text-[10px] font-mono font-semibold ${
                            r.route === 'LOCAL_DIRECT'
                              ? 'bg-emerald-500/15 text-emerald-400'
                              : r.route === 'SURGICAL_PATCH'
                                ? 'bg-cyan-500/15 text-cyan-300'
                                : r.route === 'ERROR'
                                  ? 'bg-rose-500/15 text-rose-400'
                                  : 'bg-indigo-500/15 text-indigo-300'
                          }`}
                        >
                          {r.route}
                        </span>
                        <span className="px-1.5 py-0.5 rounded bg-slate-500/15 text-[10px] font-mono text-slate-300">
                          {r.cacheTier}
                        </span>
                        {r.rerankerTriggered === 1 && (
                          <span className="px-1.5 py-0.5 rounded bg-violet-500/15 text-violet-300 text-[10px] font-mono">
                            R:{r.rerankerScore != null ? r.rerankerScore.toFixed(2) : '-'}
                          </span>
                        )}
                      </div>
                      <div className="text-[10px] font-mono text-slate-400 mt-1">
                        sim {r.similarityScore.toFixed(2)} · risk {r.riskScore.toFixed(2)} · {r.decisionStage}
                      </div>
                    </td>

                    <td className="py-3 px-3 text-right font-mono whitespace-nowrap">
                      <div className="text-cyan-300 font-semibold">{formatDurationMs(r.latencyMs)}</div>
                      <div className="text-[11px] text-slate-400">首字: {formatDurationMs(r.ttftMs)}</div>
                    </td>

                    <td className="py-3 px-4 text-right font-mono text-[11px] text-slate-400 whitespace-nowrap">
                      <div className="flex items-center justify-end gap-1.5">
                        {hasPayloads && (
                          <span
                            title="包含接收与返回报文详情"
                            className="text-[10px] text-cyan-600 dark:text-cyan-400/90"
                          >
                            报文
                          </span>
                        )}
                        <span>{formatTimeShort(r.createdAtMs)}</span>
                        <Eye className="w-3.5 h-3.5 opacity-0 group-hover:opacity-100 text-cyan-400 transition" />
                      </div>
                    </td>
                  </tr>
                );
              })}

              {!loading && rows.length === 0 && (
                <tr>
                  <td colSpan={8} className="py-12 text-center text-slate-500">
                    当前筛选条件下无 SQLite 请求日志
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>

        {/* Pagination */}
        <div className="px-4 py-3 border-t border-slate-500/15 flex items-center justify-between text-xs">
          <div className="text-slate-400 font-mono">
            第 {page + 1} / {totalPages} 页 {loading ? '· 加载中...' : ''}
          </div>
          <div className="flex items-center gap-2">
            <button
              disabled={page <= 0}
              onClick={() => setPage((p) => Math.max(0, p - 1))}
              className="px-3 py-1.5 rounded-lg bg-slate-500/10 border border-slate-500/20 disabled:opacity-40 hover:bg-slate-500/20 cursor-pointer flex items-center gap-1"
            >
              <ChevronLeft className="w-3.5 h-3.5" /> 上一页
            </button>
            <button
              disabled={page + 1 >= totalPages}
              onClick={() => setPage((p) => p + 1)}
              className="px-3 py-1.5 rounded-lg bg-slate-500/10 border border-slate-500/20 disabled:opacity-40 hover:bg-slate-500/20 cursor-pointer flex items-center gap-1"
            >
              下一页 <ChevronRight className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>
      </div>

      {/* Telemetry Slide-Over Drawer */}
      <AnimatePresence>
        {selected && activeRecord && (
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            className="fixed inset-0 z-50 bg-slate-950/60 backdrop-blur-sm flex justify-end"
            onClick={() => setSelected(null)}
          >
            <motion.aside
              initial={{ x: 520 }}
              animate={{ x: 0 }}
              exit={{ x: 520 }}
              transition={{ type: 'spring', damping: 28, stiffness: 300 }}
              onClick={(e) => e.stopPropagation()}
              className="w-full max-w-3xl h-full glass-card-strong border-l border-slate-500/25 p-6 overflow-y-auto space-y-5"
            >
              <div className="flex items-center justify-between pb-3 border-b border-slate-500/15">
                <div className="min-w-0">
                  <div className="text-xs font-mono text-cyan-600 dark:text-cyan-400">
                    SQLite Record #{activeRecord.id} · {activeRecord.method} {activeRecord.endpoint}
                  </div>
                  <h3 className="text-base font-bold font-mono mt-0.5 truncate">{activeRecord.requestId}</h3>
                  <div className="text-[11px] text-slate-400 mt-0.5">
                    {formatDateTime(activeRecord.createdAtMs)} · HTTP {activeRecord.statusCode} ·{' '}
                    {activeRecord.stream === 1 ? 'Stream SSE' : 'JSON'}
                  </div>
                </div>
                <button
                  onClick={() => setSelected(null)}
                  aria-label="关闭详情"
                  className="p-2 rounded-xl bg-slate-500/10 hover:bg-slate-500/20 cursor-pointer shrink-0"
                >
                  <X className="w-4 h-4" />
                </button>
              </div>

              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs font-mono">
                <div className="rounded-xl p-3 bg-slate-500/10 space-y-1">
                  <div className="text-slate-400 text-[10px]">Route / Cache Tier</div>
                  <div className="font-semibold text-emerald-600 dark:text-emerald-400 break-all">
                    {activeRecord.route}
                  </div>
                  <div className="text-[10px] text-slate-400 break-all">{activeRecord.cacheTier}</div>
                </div>
                <div className="rounded-xl p-3 bg-slate-500/10 space-y-1">
                  <div className="text-slate-400 text-[10px]">Decision Stage</div>
                  <div className="font-semibold break-all">{activeRecord.decisionStage}</div>
                  <div className="text-[10px] text-slate-400 break-all">guard: {activeRecord.guardReason}</div>
                </div>
                <div className="rounded-xl p-3 bg-slate-500/10 space-y-1">
                  <div className="text-slate-400 text-[10px]">Cost / Cache Savings</div>
                  <div className="font-semibold">{formatUsd(activeRecord.estimatedCostUsd)}</div>
                  <div className="text-[10px] text-emerald-600 dark:text-emerald-400">
                    省 +{formatUsd(activeRecord.estimatedSavingsUsd)}
                  </div>
                </div>
                <div className="rounded-xl p-3 bg-slate-500/10 space-y-1">
                  <div className="text-slate-400 text-[10px]">TTFT / Total Latency</div>
                  <div className="font-semibold text-cyan-600 dark:text-cyan-300">
                    {formatDurationMs(activeRecord.ttftMs)}
                  </div>
                  <div className="text-[10px] text-slate-400">总 {formatDurationMs(activeRecord.latencyMs)}</div>
                </div>
              </div>

              {/* Request & Response Payloads */}
              <div className="rounded-2xl p-4 bg-slate-500/5 border border-slate-500/15 space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <div className="text-xs font-semibold flex items-center gap-1.5">
                      请求接收体与返回体
                      {detailLoading && (
                        <span className="inline-flex items-center gap-1 text-[11px] font-normal text-cyan-500">
                          <Loader2 className="w-3.5 h-3.5 animate-spin" />
                          正在拉取完整报文...
                        </span>
                      )}
                    </div>
                    <div className="text-[11px] text-slate-400 mt-0.5">
                      展示网关实际收到的原始请求 Payload 与返还给客户端的最终响应 Payload
                    </div>
                  </div>

                  <div className="inline-flex rounded-xl p-0.5 bg-slate-500/10 border border-slate-500/15 text-[11px]">
                    {(
                      [
                        { id: 'both', label: '全部对比' },
                        { id: 'request', label: '仅看接收体' },
                        { id: 'response', label: '仅看返回体' },
                      ] as const
                    ).map((item) => (
                      <button
                        key={item.id}
                        type="button"
                        onClick={() => setBodyTab(item.id)}
                        className={`px-2.5 py-1 rounded-lg transition cursor-pointer ${
                          bodyTab === item.id
                            ? 'bg-cyan-500/20 text-cyan-700 dark:text-cyan-300 font-medium'
                            : 'text-slate-400 hover:text-slate-200'
                        }`}
                      >
                        {item.label}
                      </button>
                    ))}
                  </div>
                </div>

                {detailError && (
                  <div className="rounded-xl p-3 bg-rose-500/15 border border-rose-500/30 text-xs text-rose-400">
                    拉取完整报文失败：{detailError}
                  </div>
                )}

                {/* Request Body Panel */}
                {(bodyTab === 'both' || bodyTab === 'request') && (
                  <div className="rounded-xl border border-slate-500/20 bg-slate-900/5 dark:bg-slate-950/55 overflow-hidden">
                    <div className="px-3.5 py-2.5 border-b border-slate-500/15 flex flex-wrap items-center justify-between gap-2 bg-slate-500/5">
                      <div className="flex items-center gap-2 text-xs font-semibold">
                        <ArrowUpRight className="w-3.5 h-3.5 text-cyan-500" />
                        <span>接收请求体 (Request Body)</span>
                        <span className="font-mono text-[10px] px-1.5 py-0.5 rounded bg-slate-500/15 text-slate-400">
                          {parsedReq.byteLabel}
                        </span>
                        {parsedReq.messages.length > 0 && (
                          <span className="font-mono text-[10px] text-slate-400">
                            {parsedReq.messages.length} msgs
                            {parsedReq.tools.length > 0 ? ` · ${parsedReq.tools.length} tools` : ''}
                          </span>
                        )}
                      </div>

                      <div className="flex items-center gap-1.5 text-[11px]">
                        <button
                          type="button"
                          onClick={() => setReqViewMode(reqViewMode === 'structured' ? 'json' : 'structured')}
                          className="px-2 py-1 rounded-lg bg-slate-500/10 hover:bg-slate-500/20 border border-slate-500/20 inline-flex items-center gap-1 cursor-pointer"
                        >
                          {reqViewMode === 'structured' ? (
                            <>
                              <Code2 className="w-3 h-3" /> 格式化 JSON
                            </>
                          ) : (
                            <>
                              <FileText className="w-3 h-3" /> 结构化预览
                            </>
                          )}
                        </button>
                        <button
                          type="button"
                          disabled={parsedReq.kind === 'empty'}
                          onClick={() => copyPayload('req', parsedReq.prettyJson || parsedReq.rawText)}
                          className="px-2 py-1 rounded-lg bg-slate-500/10 hover:bg-slate-500/20 border border-slate-500/20 inline-flex items-center gap-1 cursor-pointer disabled:opacity-40"
                        >
                          {copiedKey === 'req' ? (
                            <>
                              <Check className="w-3 h-3 text-emerald-400" /> 已复制
                            </>
                          ) : (
                            <>
                              <Copy className="w-3 h-3" /> 复制
                            </>
                          )}
                        </button>
                      </div>
                    </div>

                    <div className="p-3.5">
                      {detailLoading && activeRecord.requestBody === undefined ? (
                        <div className="py-6 text-center text-xs text-slate-400 flex items-center justify-center gap-2">
                          <Loader2 className="w-4 h-4 animate-spin text-cyan-400" />
                          正在读取 request_body...
                        </div>
                      ) : parsedReq.kind === 'empty' ? (
                        <div className="py-4 text-xs text-slate-400">
                          该历史记录未持久化接收请求体（旧版本日志表或空请求体）。
                        </div>
                      ) : reqViewMode === 'json' || parsedReq.kind === 'raw' ? (
                        <pre className="max-h-[380px] overflow-auto text-[11px] leading-relaxed font-mono text-slate-800 dark:text-slate-200 whitespace-pre-wrap break-words">
                          {parsedReq.prettyJson}
                        </pre>
                      ) : (
                        <div className="space-y-3 max-h-[420px] overflow-y-auto pr-1">
                          {(parsedReq.model || parsedReq.stream !== undefined || parsedReq.temperature !== undefined) && (
                            <div className="flex flex-wrap gap-x-4 gap-y-1 text-[11px] font-mono text-slate-400 pb-2 border-b border-slate-500/15">
                              {parsedReq.model && (
                                <span>
                                  model: <b className="text-slate-700 dark:text-slate-200">{parsedReq.model}</b>
                                </span>
                              )}
                              {parsedReq.stream !== undefined && (
                                <span>
                                  stream: <b className="text-slate-700 dark:text-slate-200">{String(parsedReq.stream)}</b>
                                </span>
                              )}
                              {parsedReq.temperature !== undefined && (
                                <span>
                                  temperature:{' '}
                                  <b className="text-slate-700 dark:text-slate-200">{parsedReq.temperature}</b>
                                </span>
                              )}
                              {parsedReq.maxTokens !== undefined && (
                                <span>
                                  max_tokens:{' '}
                                  <b className="text-slate-700 dark:text-slate-200">{parsedReq.maxTokens}</b>
                                </span>
                              )}
                            </div>
                          )}

                          {parsedReq.messages.length > 0 ? (
                            <div className="space-y-2.5">
                              {parsedReq.messages.map((msg) => (
                                <div
                                  key={`${msg.index}-${msg.role}`}
                                  className="rounded-xl p-3 bg-slate-500/10 border border-slate-500/15 space-y-1.5"
                                >
                                  <div className="flex items-center justify-between gap-2">
                                    <div className="flex items-center gap-2">
                                      <span
                                        className={`px-2 py-0.5 rounded-md border text-[10px] font-mono font-semibold uppercase ${roleBadgeClass(
                                          msg.role,
                                        )}`}
                                      >
                                        {msg.role}
                                      </span>
                                      {msg.name && (
                                        <span className="text-[11px] font-mono text-slate-400">{msg.name}</span>
                                      )}
                                      {msg.toolCallId && (
                                        <span className="text-[10px] font-mono text-slate-400">
                                          tool_call_id: {msg.toolCallId}
                                        </span>
                                      )}
                                    </div>
                                    <span className="text-[10px] font-mono text-slate-400">#{msg.index + 1}</span>
                                  </div>
                                  {msg.content && (
                                    <div className="text-xs leading-relaxed text-slate-800 dark:text-slate-200 whitespace-pre-wrap break-words font-sans">
                                      {msg.content}
                                    </div>
                                  )}
                                  {msg.toolCalls && msg.toolCalls.length > 0 && (
                                    <div className="space-y-1.5 pt-1">
                                      {msg.toolCalls.map((tc, idx) => (
                                        <div
                                          key={tc.id || idx}
                                          className="rounded-lg p-2 bg-violet-500/10 border border-violet-500/20 text-[11px] font-mono"
                                        >
                                          <div className="text-violet-700 dark:text-violet-300 font-semibold flex items-center gap-1.5">
                                            <Wrench className="w-3 h-3" />
                                            {tc.name}
                                            {tc.id && <span className="text-slate-400 font-normal">({tc.id})</span>}
                                          </div>
                                          {tc.argumentsText && (
                                            <pre className="mt-1 text-[11px] text-slate-700 dark:text-slate-300 whitespace-pre-wrap break-words">
                                              {tc.argumentsText}
                                            </pre>
                                          )}
                                        </div>
                                      ))}
                                    </div>
                                  )}
                                </div>
                              ))}
                            </div>
                          ) : parsedReq.promptText ? (
                            <div className="rounded-xl p-3 bg-slate-500/10 border border-slate-500/15 text-xs whitespace-pre-wrap break-words">
                              {parsedReq.promptText}
                            </div>
                          ) : (
                            <pre className="text-[11px] font-mono text-slate-800 dark:text-slate-200 whitespace-pre-wrap break-words">
                              {parsedReq.prettyJson}
                            </pre>
                          )}

                          {parsedReq.tools.length > 0 && (
                            <details className="rounded-xl p-3 bg-slate-500/10 border border-slate-500/15">
                              <summary className="text-[11px] font-mono font-semibold cursor-pointer flex items-center gap-1.5 text-slate-600 dark:text-slate-300">
                                <Wrench className="w-3.5 h-3.5 text-cyan-500" />
                                携带工具定义 ({parsedReq.tools.length})
                              </summary>
                              <div className="mt-2.5 space-y-2">
                                {parsedReq.tools.map((tool, i) => (
                                  <div key={`${tool.name}-${i}`} className="text-[11px] font-mono space-y-1">
                                    <div className="font-semibold text-cyan-700 dark:text-cyan-300">{tool.name}</div>
                                    {tool.description && <div className="text-slate-400">{tool.description}</div>}
                                    {tool.parametersJson && (
                                      <pre className="p-2 rounded bg-slate-500/10 text-[10px] overflow-x-auto text-slate-700 dark:text-slate-300">
                                        {tool.parametersJson}
                                      </pre>
                                    )}
                                  </div>
                                ))}
                              </div>
                            </details>
                          )}
                        </div>
                      )}
                    </div>
                  </div>
                )}

                {/* Response Body Panel */}
                {(bodyTab === 'both' || bodyTab === 'response') && (
                  <div className="rounded-xl border border-slate-500/20 bg-slate-900/5 dark:bg-slate-950/55 overflow-hidden">
                    <div className="px-3.5 py-2.5 border-b border-slate-500/15 flex flex-wrap items-center justify-between gap-2 bg-slate-500/5">
                      <div className="flex items-center gap-2 text-xs font-semibold">
                        <ArrowDownLeft className="w-3.5 h-3.5 text-emerald-500" />
                        <span>返回响应体 (Response Body)</span>
                        <span className="font-mono text-[10px] px-1.5 py-0.5 rounded bg-slate-500/15 text-slate-400">
                          {parsedResp.byteLabel}
                        </span>
                        {parsedResp.finishReason && (
                          <span className="font-mono text-[10px] text-slate-400">
                            finish: {parsedResp.finishReason}
                          </span>
                        )}
                      </div>

                      <div className="flex items-center gap-1.5 text-[11px]">
                        <button
                          type="button"
                          onClick={() => setRespViewMode(respViewMode === 'structured' ? 'json' : 'structured')}
                          className="px-2 py-1 rounded-lg bg-slate-500/10 hover:bg-slate-500/20 border border-slate-500/20 inline-flex items-center gap-1 cursor-pointer"
                        >
                          {respViewMode === 'structured' ? (
                            <>
                              <Code2 className="w-3 h-3" /> 格式化 JSON
                            </>
                          ) : (
                            <>
                              <FileText className="w-3 h-3" /> 结构化预览
                            </>
                          )}
                        </button>
                        <button
                          type="button"
                          disabled={parsedResp.kind === 'empty'}
                          onClick={() => copyPayload('resp', parsedResp.prettyJson || parsedResp.rawText)}
                          className="px-2 py-1 rounded-lg bg-slate-500/10 hover:bg-slate-500/20 border border-slate-500/20 inline-flex items-center gap-1 cursor-pointer disabled:opacity-40"
                        >
                          {copiedKey === 'resp' ? (
                            <>
                              <Check className="w-3 h-3 text-emerald-400" /> 已复制
                            </>
                          ) : (
                            <>
                              <Copy className="w-3 h-3" /> 复制
                            </>
                          )}
                        </button>
                      </div>
                    </div>

                    <div className="p-3.5">
                      {detailLoading && activeRecord.responseBody === undefined ? (
                        <div className="py-6 text-center text-xs text-slate-400 flex items-center justify-center gap-2">
                          <Loader2 className="w-4 h-4 animate-spin text-emerald-400" />
                          正在读取 response_body...
                        </div>
                      ) : parsedResp.kind === 'empty' ? (
                        <div className="py-4 text-xs text-slate-400">
                          该历史记录未持久化返回响应体（旧版本日志表或无返回体）。
                        </div>
                      ) : respViewMode === 'json' || parsedResp.kind === 'raw' ? (
                        <pre className="max-h-[380px] overflow-auto text-[11px] leading-relaxed font-mono text-slate-800 dark:text-slate-200 whitespace-pre-wrap break-words">
                          {parsedResp.prettyJson}
                        </pre>
                      ) : (
                        <div className="space-y-3 max-h-[420px] overflow-y-auto pr-1">
                          {(parsedResp.model || parsedResp.usage) && (
                            <div className="flex flex-wrap gap-x-4 gap-y-1 text-[11px] font-mono text-slate-400 pb-2 border-b border-slate-500/15">
                              {parsedResp.model && (
                                <span>
                                  model: <b className="text-slate-700 dark:text-slate-200">{parsedResp.model}</b>
                                </span>
                              )}
                              {parsedResp.usage?.promptTokens != null && (
                                <span>
                                  prompt_tokens:{' '}
                                  <b className="text-slate-700 dark:text-slate-200">{parsedResp.usage.promptTokens}</b>
                                </span>
                              )}
                              {parsedResp.usage?.completionTokens != null && (
                                <span>
                                  completion_tokens:{' '}
                                  <b className="text-slate-700 dark:text-slate-200">
                                    {parsedResp.usage.completionTokens}
                                  </b>
                                </span>
                              )}
                              {parsedResp.usage?.cachedTokens != null && (
                                <span>
                                  cached_tokens:{' '}
                                  <b className="text-emerald-600 dark:text-emerald-400">
                                    {parsedResp.usage.cachedTokens}
                                  </b>
                                </span>
                              )}
                            </div>
                          )}

                          {parsedResp.error && (
                            <div className="rounded-xl p-3 bg-rose-500/15 border border-rose-500/30 text-xs font-mono text-rose-700 dark:text-rose-300 space-y-1">
                              <div className="font-semibold">
                                Error {parsedResp.error.status ?? ''}{' '}
                                {parsedResp.error.code ? `(${parsedResp.error.code})` : ''}
                              </div>
                              <div className="whitespace-pre-wrap break-words">{parsedResp.error.message}</div>
                            </div>
                          )}

                          {parsedResp.assistantContent && (
                            <div className="rounded-xl p-3 bg-slate-500/10 border border-slate-500/15 space-y-1.5">
                              <span className="inline-block px-2 py-0.5 rounded-md border text-[10px] font-mono font-semibold uppercase bg-emerald-500/15 text-emerald-700 dark:text-emerald-300 border-emerald-500/25">
                                assistant
                              </span>
                              <div className="text-xs leading-relaxed text-slate-800 dark:text-slate-200 whitespace-pre-wrap break-words font-sans">
                                {parsedResp.assistantContent}
                              </div>
                            </div>
                          )}

                          {parsedResp.toolCalls.length > 0 && (
                            <div className="space-y-2">
                              {parsedResp.toolCalls.map((tc, idx) => (
                                <div
                                  key={tc.id || idx}
                                  className="rounded-xl p-3 bg-violet-500/10 border border-violet-500/20 text-[11px] font-mono space-y-1.5"
                                >
                                  <div className="font-semibold text-violet-700 dark:text-violet-300 flex items-center gap-1.5">
                                    <Wrench className="w-3.5 h-3.5" />
                                    tool_call: {tc.name}
                                    {tc.id && <span className="text-slate-400 font-normal">({tc.id})</span>}
                                  </div>
                                  {tc.argumentsText && (
                                    <pre className="p-2 rounded bg-slate-500/10 text-slate-800 dark:text-slate-200 whitespace-pre-wrap break-words">
                                      {tc.argumentsText}
                                    </pre>
                                  )}
                                </div>
                              ))}
                            </div>
                          )}

                          {!parsedResp.error &&
                            !parsedResp.assistantContent &&
                            parsedResp.toolCalls.length === 0 && (
                              <pre className="text-[11px] font-mono text-slate-800 dark:text-slate-200 whitespace-pre-wrap break-words">
                                {parsedResp.prettyJson}
                              </pre>
                            )}

                          {parsedResp.edkvm && (
                            <details className="rounded-xl p-3 bg-slate-500/10 border border-slate-500/15">
                              <summary className="text-[11px] font-mono font-semibold cursor-pointer text-slate-600 dark:text-slate-300">
                                响应附加 edkvm 语义缓存元信息
                              </summary>
                              <pre className="mt-2 text-[11px] font-mono text-slate-700 dark:text-slate-300 overflow-x-auto">
                                {JSON.stringify(parsedResp.edkvm, null, 2)}
                              </pre>
                            </details>
                          )}
                        </div>
                      )}
                    </div>
                  </div>
                )}
              </div>

              <div className="rounded-2xl p-4 bg-slate-500/5 border border-slate-500/15 space-y-2">
                <div className="text-xs font-semibold">ED-KVM 语义与 DAG 内核字段</div>
                <div className="grid grid-cols-2 gap-y-1.5 gap-x-4 text-[11px] font-mono">
                  <div>similarity_score: <b>{activeRecord.similarityScore.toFixed(4)}</b></div>
                  <div>reranker_score: <b>{activeRecord.rerankerScore != null ? activeRecord.rerankerScore.toFixed(4) : 'NULL'}</b></div>
                  <div>risk_score: <b>{activeRecord.riskScore.toFixed(4)}</b></div>
                  <div>lambda_t: <b>{activeRecord.lambdaT.toFixed(4)}</b></div>
                  <div>dag_nodes (hit/miss/total): <b>{activeRecord.dagCachedNodes}/{activeRecord.dagMissNodes}/{activeRecord.dagNodeCount}</b></div>
                  <div>dag_decision: <b>{activeRecord.dagDecision || 'NULL'}</b></div>
                  <div>partial_hit: <b>{activeRecord.wasPartialHit}</b></div>
                  <div>coalesced: <b>{activeRecord.wasCoalesced}</b></div>
                  <div>decontextualized: <b>{activeRecord.wasDecontextualized}</b></div>
                  <div>writeback_skipped: <b>{activeRecord.writebackSkipped}</b></div>
                  <div>roi_gate_bypassed: <b>{activeRecord.roiGateBypassed}</b></div>
                  <div>fail_open_triggered: <b>{activeRecord.failOpenTriggered}</b></div>
                  <div>namespace: <b>{activeRecord.namespace}</b></div>
                  <div>finish_reason: <b>{activeRecord.finishReason || 'NULL'}</b></div>
                </div>
                {activeRecord.errorMessage && (
                  <div className="mt-2 p-2.5 rounded-lg bg-rose-500/15 border border-rose-500/30 text-rose-400 font-mono text-[11px]">
                    error_message: {activeRecord.errorMessage}
                  </div>
                )}
              </div>

              <details className="rounded-2xl p-4 bg-slate-500/5 border border-slate-500/15">
                <summary className="text-xs font-semibold cursor-pointer">原始 SQLite JSON 行数据</summary>
                <pre className="mt-3 text-[11px] font-mono overflow-x-auto text-slate-600 dark:text-slate-300">
                  {JSON.stringify(activeRecord, null, 2)}
                </pre>
              </details>
            </motion.aside>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}
