import { useState } from 'react';
import { Database, Download, Play, Terminal } from 'lucide-react';
import { executeSql } from '../lib/api';
import type { SqlQueryResult } from '../types';

interface SqlStudioProps {
  dbPath?: string;
}

const PRESET_QUERIES: Array<{ label: string; sql: string }> = [
  {
    label: '各模型命中率与节省汇总',
    sql: `SELECT
  real_model,
  COUNT(*) AS reqs,
  ROUND(100.0 * SUM(CASE WHEN route IN ('LOCAL_DIRECT','SURGICAL_PATCH') AND status_code < 400 THEN 1 ELSE 0 END) / COUNT(*), 2) AS hit_rate_pct,
  SUM(total_tokens) AS total_tokens,
  SUM(cached_tokens + output_tokens_saved) AS saved_tokens,
  ROUND(SUM(estimated_cost_usd), 4) AS cost_usd,
  ROUND(SUM(estimated_savings_usd), 4) AS savings_usd,
  ROUND(AVG(ttft_ms), 1) AS avg_ttft_ms
FROM api_request_logs
GROUP BY real_model
ORDER BY total_tokens DESC;`,
  },
  {
    label: '按小时流量与缓存节省趋势',
    sql: `SELECT
  strftime('%Y-%m-%d %H:00', created_at_ms / 1000, 'unixepoch', 'localtime') AS hour_bucket,
  COUNT(*) AS reqs,
  SUM(CASE WHEN route = 'LOCAL_DIRECT' THEN 1 ELSE 0 END) AS direct_hits,
  SUM(CASE WHEN route = 'SURGICAL_PATCH' THEN 1 ELSE 0 END) AS partial_hits,
  SUM(CASE WHEN route = 'FULL_ORACLE' THEN 1 ELSE 0 END) AS misses,
  ROUND(SUM(estimated_savings_usd), 4) AS savings_usd
FROM api_request_logs
GROUP BY hour_bucket
ORDER BY hour_bucket DESC
LIMIT 48;`,
  },
  {
    label: 'Reranker 灰区精排效果分析',
    sql: `SELECT
  decision_stage,
  COUNT(*) AS reqs,
  ROUND(AVG(similarity_score), 4) AS avg_sim,
  ROUND(AVG(reranker_score), 4) AS avg_rerank,
  ROUND(AVG(risk_score), 4) AS avg_risk,
  ROUND(AVG(latency_ms), 1) AS avg_latency_ms
FROM api_request_logs
WHERE reranker_triggered = 1
GROUP BY decision_stage
ORDER BY reqs DESC;`,
  },
  {
    label: 'DAG 部分命中与 Path-B 节省',
    sql: `SELECT
  dag_decision,
  COUNT(*) AS reqs,
  SUM(dag_cached_nodes) AS cached_nodes,
  SUM(dag_node_count) AS total_nodes,
  SUM(path_b_anchor_tokens) AS anchor_tokens,
  ROUND(SUM(estimated_savings_usd), 4) AS savings_usd
FROM api_request_logs
WHERE dag_node_count > 0
GROUP BY dag_decision
ORDER BY reqs DESC;`,
  },
  {
    label: '查看表结构 (PRAGMA table_info)',
    sql: `PRAGMA table_info(api_request_logs);`,
  },
];

export function SqlStudio({ dbPath }: SqlStudioProps) {
  const [sql, setSql] = useState(PRESET_QUERIES[0].sql);
  const [result, setResult] = useState<SqlQueryResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [running, setRunning] = useState(false);

  async function runQuery(customSql?: string) {
    const queryText = customSql ?? sql;
    setRunning(true);
    setError(null);
    try {
      const res = await executeSql(queryText, dbPath);
      setResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setRunning(false);
    }
  }

  function downloadCsv() {
    if (!result || result.columns.length === 0) return;
    const header = result.columns.join(',');
    const lines = result.rows.map((row) =>
      result.columns
        .map((c) => {
          const val = row[c] ?? '';
          const str = String(val).replace(/"/g, '""');
          return `"${str}"`;
        })
        .join(','),
    );
    const blob = new Blob([[header, ...lines].join('\n')], { type: 'text/csv;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'edkvm-sql-export.csv';
    a.click();
    URL.revokeObjectURL(url);
  }

  return (
    <div className="space-y-5">
      <div className="glass-card rounded-3xl p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <Terminal className="w-4 h-4 text-cyan-400" />
            <h2 className="text-sm font-semibold">SQLite 只读自由分析台 (Read-Only SQL Studio)</h2>
            <span className="text-[11px] font-mono px-2 py-0.5 rounded bg-emerald-500/15 text-emerald-400 border border-emerald-500/20">
              table: api_request_logs · SQLite Readonly
            </span>
          </div>
          <div className="flex items-center gap-2">
            {result && result.rows.length > 0 && (
              <button
                onClick={downloadCsv}
                className="px-3 py-1.5 rounded-xl text-xs bg-slate-500/10 hover:bg-slate-500/20 border border-slate-500/20 flex items-center gap-1.5 cursor-pointer"
              >
                <Download className="w-3.5 h-3.5" /> 导出 CSV
              </button>
            )}
            <button
              onClick={() => runQuery()}
              disabled={running}
              className="px-4 py-1.5 rounded-xl text-xs font-semibold bg-gradient-to-r from-cyan-500 to-emerald-500 text-slate-950 hover:brightness-110 transition cursor-pointer flex items-center gap-1.5 disabled:opacity-50"
            >
              <Play className="w-3.5 h-3.5" />
              {running ? '执行中...' : '运行 SQL (Ctrl+Enter)'}
            </button>
          </div>
        </div>

        {/* Preset Query Chips */}
        <div className="flex flex-wrap gap-2">
          {PRESET_QUERIES.map((p) => (
            <button
              key={p.label}
              onClick={() => {
                setSql(p.sql);
                void runQuery(p.sql);
              }}
              className="px-3 py-1.5 rounded-xl text-xs bg-slate-500/10 hover:bg-cyan-500/15 border border-slate-500/20 hover:border-cyan-400/40 transition cursor-pointer flex items-center gap-1.5"
            >
              <Database className="w-3 h-3 text-cyan-400" />
              {p.label}
            </button>
          ))}
        </div>

        {/* Editor */}
        <textarea
          value={sql}
          onChange={(e) => setSql(e.target.value)}
          onKeyDown={(e) => {
            if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
              e.preventDefault();
              void runQuery();
            }
          }}
          rows={7}
          spellCheck={false}
          className="w-full rounded-2xl p-4 font-mono text-xs bg-slate-950/75 text-cyan-100 border border-slate-500/25 focus:border-cyan-400/60 focus:outline-none leading-relaxed"
        />

        {error && (
          <div className="rounded-xl p-3 bg-rose-500/15 border border-rose-500/30 text-xs font-mono text-rose-300">
            {error}
          </div>
        )}
      </div>

      {/* Results Table */}
      {result && (
        <div className="glass-card rounded-3xl overflow-hidden">
          <div className="px-5 py-3 border-b border-slate-500/15 flex items-center justify-between text-xs font-mono text-slate-400">
            <span>
              返回 {result.returnedCount} 行{result.truncated ? `（总计 ${result.rowCount} 行，已截断至 1000 行）` : ''}
            </span>
            <span className="text-emerald-400">耗时 {result.durationMs} ms</span>
          </div>
          <div className="overflow-x-auto max-h-[520px]">
            <table className="w-full text-left text-xs font-mono">
              <thead className="sticky top-0 glass-card-strong border-b border-slate-500/20 text-slate-300">
                <tr>
                  {result.columns.map((col) => (
                    <th key={col} className="py-2.5 px-3 font-semibold whitespace-nowrap">
                      {col}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-500/10">
                {result.rows.map((row, rIdx) => (
                  <tr key={rIdx} className="hover:bg-slate-500/5">
                    {result.columns.map((col) => (
                      <td key={col} className="py-2 px-3 whitespace-nowrap text-slate-200 dark:text-slate-200">
                        {row[col] === null ? (
                          <span className="text-slate-500 italic">NULL</span>
                        ) : (
                          String(row[col])
                        )}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
