import { useEffect, useState } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import { ChevronLeft, ChevronRight, Download, Eye, Filter, Search, X } from 'lucide-react';
import { fetchLogs } from '../lib/api';
import { formatCompactNumber, formatDateTime, formatDurationMs, formatTimeShort, formatUsd } from '../lib/format';
import type { RequestLog, TimeWindow } from '../types';

interface RequestInspectorProps {
  windowName: TimeWindow;
  dbPath?: string;
  refreshToken: number;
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
                <th className="py-3 px-4 font-medium text-right">时间</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-500/10">
              {rows.map((r) => {
                const ok = r.statusCode < 400 && r.route !== 'ERROR';
                const cachedTotal = r.cachedTokens + r.outputTokensSaved;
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
        {selected && (
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            className="fixed inset-0 z-50 bg-slate-950/60 backdrop-blur-sm flex justify-end"
            onClick={() => setSelected(null)}
          >
            <motion.aside
              initial={{ x: 420 }}
              animate={{ x: 0 }}
              exit={{ x: 420 }}
              transition={{ type: 'spring', damping: 28, stiffness: 300 }}
              onClick={(e) => e.stopPropagation()}
              className="w-full max-w-xl h-full glass-card-strong border-l border-slate-500/25 p-6 overflow-y-auto space-y-5"
            >
              <div className="flex items-center justify-between pb-3 border-b border-slate-500/15">
                <div>
                  <div className="text-xs font-mono text-cyan-400">SQLite Record #{selected.id}</div>
                  <h3 className="text-base font-bold font-mono mt-0.5">{selected.requestId}</h3>
                  <div className="text-[11px] text-slate-400 mt-0.5">{formatDateTime(selected.createdAtMs)}</div>
                </div>
                <button
                  onClick={() => setSelected(null)}
                  className="p-2 rounded-xl bg-slate-500/10 hover:bg-slate-500/20 cursor-pointer"
                >
                  <X className="w-4 h-4" />
                </button>
              </div>

              <div className="grid grid-cols-2 gap-3 text-xs font-mono">
                <div className="rounded-xl p-3 bg-slate-500/10">
                  <div className="text-slate-400 text-[10px]">Route / Cache Tier</div>
                  <div className="font-semibold mt-1 text-emerald-400">
                    {selected.route} · {selected.cacheTier}
                  </div>
                </div>
                <div className="rounded-xl p-3 bg-slate-500/10">
                  <div className="text-slate-400 text-[10px]">Decision Stage / Guard</div>
                  <div className="font-semibold mt-1">
                    {selected.decisionStage} ({selected.guardReason})
                  </div>
                </div>
                <div className="rounded-xl p-3 bg-slate-500/10">
                  <div className="text-slate-400 text-[10px]">Cost / Cache Savings</div>
                  <div className="font-semibold mt-1">
                    支出 {formatUsd(selected.estimatedCostUsd)} · 节省{' '}
                    <span className="text-emerald-400">+{formatUsd(selected.estimatedSavingsUsd)}</span>
                  </div>
                </div>
                <div className="rounded-xl p-3 bg-slate-500/10">
                  <div className="text-slate-400 text-[10px]">TTFT / Total Latency</div>
                  <div className="font-semibold mt-1 text-cyan-300">
                    {formatDurationMs(selected.ttftMs)} / {formatDurationMs(selected.latencyMs)}
                  </div>
                </div>
              </div>

              <div className="rounded-2xl p-4 bg-slate-500/5 border border-slate-500/15 space-y-2">
                <div className="text-xs font-semibold">ED-KVM 语义与 DAG 内核字段</div>
                <div className="grid grid-cols-2 gap-y-1.5 gap-x-4 text-[11px] font-mono">
                  <div>similarity_score: <b>{selected.similarityScore.toFixed(4)}</b></div>
                  <div>reranker_score: <b>{selected.rerankerScore != null ? selected.rerankerScore.toFixed(4) : 'NULL'}</b></div>
                  <div>risk_score: <b>{selected.riskScore.toFixed(4)}</b></div>
                  <div>lambda_t: <b>{selected.lambdaT.toFixed(4)}</b></div>
                  <div>dag_nodes (hit/miss/total): <b>{selected.dagCachedNodes}/{selected.dagMissNodes}/{selected.dagNodeCount}</b></div>
                  <div>dag_decision: <b>{selected.dagDecision || 'NULL'}</b></div>
                  <div>partial_hit: <b>{selected.wasPartialHit}</b></div>
                  <div>coalesced: <b>{selected.wasCoalesced}</b></div>
                  <div>decontextualized: <b>{selected.wasDecontextualized}</b></div>
                  <div>writeback_skipped: <b>{selected.writebackSkipped}</b></div>
                  <div>roi_gate_bypassed: <b>{selected.roiGateBypassed}</b></div>
                  <div>fail_open_triggered: <b>{selected.failOpenTriggered}</b></div>
                  <div>namespace: <b>{selected.namespace}</b></div>
                  <div>finish_reason: <b>{selected.finishReason || 'NULL'}</b></div>
                </div>
                {selected.errorMessage && (
                  <div className="mt-2 p-2.5 rounded-lg bg-rose-500/15 border border-rose-500/30 text-rose-300 font-mono text-[11px]">
                    error_message: {selected.errorMessage}
                  </div>
                )}
              </div>

              <details className="rounded-2xl p-4 bg-slate-500/5 border border-slate-500/15">
                <summary className="text-xs font-semibold cursor-pointer">原始 SQLite JSON 行数据</summary>
                <pre className="mt-3 text-[11px] font-mono overflow-x-auto text-slate-300">
                  {JSON.stringify(selected, null, 2)}
                </pre>
              </details>
            </motion.aside>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}
