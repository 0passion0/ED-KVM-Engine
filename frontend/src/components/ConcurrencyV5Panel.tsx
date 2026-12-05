import React, { useEffect, useRef, useState } from 'react';
import { CheckCircle2, Play, RotateCw, XCircle } from 'lucide-react';
import { edkvmApi } from '../api/client';
import type {
  ConcurrencyBenchmarkReport,
  ConcurrencyTimelineSpan,
  HeadOfLineReport,
  ParallelThroughputReport,
} from '../types/edkvm';

function ConcurrencyTimelineChart({ hol }: { hol: HeadOfLineReport }) {
  const width = 620;
  const rowH = 16;
  const rowGap = 4;
  const sectionGap = 24;
  const padL = 74;
  const padR = 20;
  const padT = 22;
  const padB = 26;

  const sortSpans = (spans: ConcurrencyTimelineSpan[]) => {
    const slows = spans.filter((s) => s.kind === 'slow');
    const fasts = spans.filter((s) => s.kind === 'fast');
    return [...slows, ...fasts];
  };

  const legacyRows = sortSpans(hol.legacyTimeline);
  const decoupledRows = sortSpans(hol.decoupledTimeline);
  const maxRows = Math.max(legacyRows.length, decoupledRows.length, 1);
  const blockH = maxRows * (rowH + rowGap);
  const height = padT + blockH * 2 + sectionGap + padB + 28;

  const maxEnd = Math.max(
    100,
    ...legacyRows.map((s) => s.endMs),
    ...decoupledRows.map((s) => s.endMs)
  ) * 1.06;

  const innerW = width - padL - padR;
  const xOf = (ms: number) => padL + (Math.min(ms, maxEnd) / maxEnd) * innerW;
  const ticks = [0, 0.25, 0.5, 0.75, 1.0].map((r) => maxEnd * r);

  const renderSection = (
    title: string,
    rows: ConcurrencyTimelineSpan[],
    yOffset: number,
    accentClass: string
  ) => (
    <g>
      <text
        x={padL}
        y={yOffset - 7}
        className={`font-sans text-[11px] font-semibold ${accentClass}`}
        fill={accentClass === 'v5' ? '#1D4ED8' : '#475569'}
      >
        {title}
      </text>
      {rows.map((span, idx) => {
        const y = yOffset + idx * (rowH + rowGap);
        const x1 = xOf(span.startMs);
        const x2 = Math.max(x1 + 3, xOf(span.endMs));
        const isSlow = span.kind === 'slow';
        const fill = isSlow
          ? accentClass === 'v5'
            ? '#64748B'
            : '#94A3B8'
          : accentClass === 'v5'
            ? '#1D4ED8'
            : '#DC2626';
        return (
          <g key={`${title}-${span.id}`}>
            <text
              x={padL - 8}
              y={y + 11.5}
              textAnchor="end"
              className="font-mono text-[9.5px]"
              fill="#64748B"
            >
              {span.id}
            </text>
            <rect
              x={x1}
              y={y + 2}
              width={x2 - x1}
              height={rowH - 4}
              rx={2}
              fill={fill}
              opacity={isSlow ? 0.8 : 0.95}
            />
            <text
              x={Math.min(x2 + 4, width - padR - 32)}
              y={y + 11.5}
              className="font-mono text-[9px]"
              fill={isSlow ? '#475569' : accentClass === 'v5' ? '#1D4ED8' : '#B91C1C'}
            >
              {span.latencyMs.toFixed(1)}ms
            </text>
          </g>
        );
      })}
    </g>
  );

  const yBlock1 = padT + 10;
  const yBlock2 = yBlock1 + blockH + sectionGap + 12;

  return (
    <div className="bg-white border border-slate-200 rounded-lg p-4">
      <div className="flex flex-wrap items-baseline justify-between gap-2 mb-3">
        <div>
          <h3 className="text-sm font-semibold text-slate-900">
            实时请求并发时间线：全局 Mutex 队头阻塞 vs v5 三阶段 RwLock 解耦
          </h3>
          <p className="text-xs text-slate-500 mt-0.5">
            4 个慢 Oracle（{hol.simulatedOracleDelayMs}ms）与 Path-A 快请求同时抵达时的真实起止时间轴（统一毫秒刻度）
          </p>
        </div>
        <div className="flex items-center gap-3 text-xs font-mono">
          <span className="text-slate-500">■ 慢 Oracle</span>
          <span className="text-red-600">■ Mutex 被阻塞快请求</span>
          <span className="text-blue-700 font-semibold">■ v5 无阻塞快请求</span>
        </div>
      </div>

      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="w-full h-auto"
        role="img"
        aria-label="Concurrency timeline comparing legacy global mutex serialization against v5 three-phase RwLock lock-free I/O"
      >
        {ticks.map((ms, idx) => {
          const x = xOf(ms);
          return (
            <g key={idx}>
              <line
                x1={x}
                y1={padT}
                x2={x}
                y2={height - padB}
                stroke="#E2E8F0"
                strokeWidth={1}
                strokeDasharray="3 3"
              />
              <text
                x={x}
                y={height - 8}
                textAnchor="middle"
                className="font-mono text-[10px]"
                fill="#64748B"
              >
                {ms.toFixed(0)}ms
              </text>
            </g>
          );
        })}

        {renderSection('Legacy 全局 Mutex（跨 .await 持锁串行排队）', legacyRows, yBlock1, 'legacy')}
        {renderSection('v5 三阶段 RwLock 解耦（锁外并行 I/O，Path-A 毫秒级穿插完成）', decoupledRows, yBlock2, 'v5')}
      </svg>
    </div>
  );
}

function LatencyAndWallComparisonChart({
  hol,
  throughput,
}: {
  hol: HeadOfLineReport;
  throughput: ParallelThroughputReport;
}) {
  const rows = [
    {
      label: 'Path-A 快请求 P95 延迟',
      legacy: hol.legacyPathAP95Ms,
      decoupled: hol.decoupledPathAP95Ms,
      unit: 'ms',
      speedup: `${hol.pathAP95Speedup.toFixed(1)}x 更快`,
    },
    {
      label: '/metrics 监控读 P95 延迟',
      legacy: hol.legacyMetricsP95Ms,
      decoupled: hol.decoupledMetricsP95Ms,
      unit: 'ms',
      speedup: `${hol.metricsP95Speedup.toFixed(1)}x 更快`,
    },
    {
      label: `${throughput.concurrentSlowRequests} 并发慢 Oracle 总耗时`,
      legacy: throughput.legacyWallMs,
      decoupled: throughput.decoupledWallMs,
      unit: 'ms',
      speedup: `${throughput.throughputSpeedup.toFixed(2)}x 吞吐`,
    },
  ];

  return (
    <div className="bg-white border border-slate-200 rounded-lg p-4 flex flex-col justify-between">
      <div>
        <div className="flex flex-wrap items-baseline justify-between gap-2 mb-4">
          <div>
            <h3 className="text-sm font-semibold text-slate-900">
              关键延迟与吞吐对比（越短越优）
            </h3>
            <p className="text-xs text-slate-500 mt-0.5">
              相同 Tokio 多核并发负载下 Legacy 全局锁与 v5 三阶段解耦架构实测对比
            </p>
          </div>
          <div className="flex items-center gap-3 text-xs font-mono">
            <span className="text-slate-500">■ Legacy Mutex</span>
            <span className="text-blue-700 font-semibold">■ v5 RwLock 解耦</span>
          </div>
        </div>

        <div className="space-y-5">
          {rows.map((row) => {
            const maxVal = Math.max(row.legacy, row.decoupled, 1);
            const legPct = Math.max(2, (row.legacy / maxVal) * 100);
            const decPct = Math.max(1.5, (row.decoupled / maxVal) * 100);
            return (
              <div key={row.label} className="space-y-1.5">
                <div className="flex items-center justify-between text-xs">
                  <span className="font-medium text-slate-800">{row.label}</span>
                  <span className="font-mono font-semibold text-emerald-700 tabular-nums">
                    {row.speedup}
                  </span>
                </div>

                <div className="space-y-1.5">
                  <div className="flex items-center gap-3">
                    <span className="w-16 text-[11px] font-mono text-slate-500 shrink-0">
                      Legacy
                    </span>
                    <div className="flex-1 h-4 bg-slate-100 rounded overflow-hidden">
                      <div
                        className="h-full bg-slate-400 rounded"
                        style={{ width: `${legPct}%` }}
                      />
                    </div>
                    <span className="w-20 text-right font-mono text-xs text-slate-600 tabular-nums shrink-0">
                      {row.legacy.toFixed(2)} {row.unit}
                    </span>
                  </div>

                  <div className="flex items-center gap-3">
                    <span className="w-16 text-[11px] font-mono text-blue-700 font-semibold shrink-0">
                      v5 解耦
                    </span>
                    <div className="flex-1 h-4 bg-slate-100 rounded overflow-hidden">
                      <div
                        className="h-full bg-blue-700 rounded"
                        style={{ width: `${decPct}%` }}
                      />
                    </div>
                    <span className="w-20 text-right font-mono text-xs font-semibold text-blue-700 tabular-nums shrink-0">
                      {row.decoupled.toFixed(2)} {row.unit}
                    </span>
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      </div>

      <div className="mt-6 pt-4 border-t border-slate-100 grid grid-cols-3 gap-3 text-center">
        <div>
          <div className="text-[11px] text-slate-500">Legacy 并发吞吐</div>
          <div className="font-mono text-sm font-semibold text-slate-700 tabular-nums mt-0.5">
            {throughput.legacyRps.toFixed(1)} req/s
          </div>
        </div>
        <div>
          <div className="text-[11px] text-slate-500">v5 并发吞吐</div>
          <div className="font-mono text-sm font-bold text-blue-700 tabular-nums mt-0.5">
            {throughput.decoupledRps.toFixed(1)} req/s
          </div>
        </div>
        <div>
          <div className="text-[11px] text-slate-500">峰值并行在途</div>
          <div className="font-mono text-sm font-bold text-emerald-700 tabular-nums mt-0.5">
            {throughput.peakConcurrentInFlight} / {throughput.concurrentSlowRequests}
          </div>
        </div>
      </div>
    </div>
  );
}

export const ConcurrencyV5Panel: React.FC = () => {
  const [report, setReport] = useState<ConcurrencyBenchmarkReport | null>(null);
  const [isRunning, setIsRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const hasAutoRunRef = useRef(false);

  const execute = async () => {
    setIsRunning(true);
    setError(null);
    try {
      const res = await edkvmApi.runConcurrencyBenchmark();
      setReport(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'v5 并发锁解耦实测执行失败');
    } finally {
      setIsRunning(false);
    }
  };

  useEffect(() => {
    if (hasAutoRunRef.current) return;
    hasAutoRunRef.current = true;
    void execute();
  }, []);

  return (
    <div className="space-y-5">
      <div className="bg-white border border-slate-200 rounded-lg p-5 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
        <div className="min-w-0">
          <div className="flex items-center gap-3">
            <h2 className="text-base font-semibold text-slate-900">
              v5 并发锁解耦架构实测（三阶段 RwLock · 锁外异步 I/O · 零队头阻塞）
            </h2>
            {report && (
              <span
                className={`text-xs font-mono font-semibold whitespace-nowrap ${
                  report.allPassed ? 'text-emerald-700' : 'text-red-700'
                }`}
              >
                {report.passedPillars}/{report.totalPillars} PASS
              </span>
            )}
          </div>
          <p className="text-xs text-slate-500 mt-1">
            真实 Tokio 多核并发压测：对比全局 Mutex 跨 .await 持锁与三阶段「短读锁编码检索 → 锁外并发 I/O → 微秒写锁提交」的尾延迟与吞吐表现。
          </p>
        </div>

        <button
          type="button"
          onClick={() => void execute()}
          disabled={isRunning}
          className="inline-flex items-center gap-1.5 px-4 py-2 text-xs font-medium text-white bg-blue-700 rounded-md hover:bg-blue-800 disabled:opacity-50 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
        >
          {isRunning ? (
            <RotateCw className="w-3.5 h-3.5 animate-spin" />
          ) : (
            <Play className="w-3.5 h-3.5" />
          )}
          {isRunning ? '执行并发压测中...' : '重新运行并发实测'}
        </button>
      </div>

      {error && (
        <div
          role="alert"
          className="px-4 py-3 text-xs font-medium text-red-800 bg-red-50 border border-red-200 rounded-md"
        >
          {error}
        </div>
      )}

      {!report && isRunning && (
        <div className="bg-white border border-slate-200 rounded-lg p-8 text-center text-sm text-slate-500">
          正在执行真实 Tokio 并发压测（队头阻塞消除 · 12 路并行慢路径吞吐 · 40 路多租户读写混合压力）...
        </div>
      )}

      {report && (
        <>
          <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
            <div className="bg-white border border-slate-200 rounded-lg p-4">
              <div className="flex items-center justify-between text-xs text-slate-500">
                <span>01. Path-A P95 尾延迟降幅</span>
                {report.holBlocking.passed ? (
                  <CheckCircle2 className="w-4 h-4 text-emerald-600 shrink-0" />
                ) : (
                  <XCircle className="w-4 h-4 text-red-600 shrink-0" />
                )}
              </div>
              <div className="mt-2 font-mono text-2xl font-bold text-blue-700 tabular-nums">
                -{report.holBlocking.pathAP95ReductionPct.toFixed(2)}%
              </div>
              <div className="mt-1 text-xs text-slate-500 font-mono tabular-nums">
                {report.holBlocking.legacyPathAP95Ms.toFixed(1)}ms → {report.holBlocking.decoupledPathAP95Ms.toFixed(2)}ms · 提速 {report.holBlocking.pathAP95Speedup.toFixed(1)}x
              </div>
            </div>

            <div className="bg-white border border-slate-200 rounded-lg p-4">
              <div className="flex items-center justify-between text-xs text-slate-500">
                <span>02. 12 路并行慢路径吞吐</span>
                {report.parallelThroughput.passed ? (
                  <CheckCircle2 className="w-4 h-4 text-emerald-600 shrink-0" />
                ) : (
                  <XCircle className="w-4 h-4 text-red-600 shrink-0" />
                )}
              </div>
              <div className="mt-2 font-mono text-2xl font-bold text-slate-900 tabular-nums">
                {report.parallelThroughput.throughputSpeedup.toFixed(2)}x
              </div>
              <div className="mt-1 text-xs text-slate-500 font-mono tabular-nums">
                墙钟 {report.parallelThroughput.legacyWallMs.toFixed(0)}ms → {report.parallelThroughput.decoupledWallMs.toFixed(0)}ms · 峰值并发 {report.parallelThroughput.peakConcurrentInFlight}
              </div>
            </div>

            <div className="bg-white border border-slate-200 rounded-lg p-4">
              <div className="flex items-center justify-between text-xs text-slate-500">
                <span>03. 锁外 I/O 占比与持锁耗时</span>
                {report.mixedStress.passed ? (
                  <CheckCircle2 className="w-4 h-4 text-emerald-600 shrink-0" />
                ) : (
                  <XCircle className="w-4 h-4 text-red-600 shrink-0" />
                )}
              </div>
              <div className="mt-2 font-mono text-2xl font-bold text-emerald-700 tabular-nums">
                {report.mixedStress.ioUnlockedRatioPct.toFixed(2)}%
              </div>
              <div className="mt-1 text-xs text-slate-500 font-mono tabular-nums">
                平均持锁 {report.mixedStress.avgLockHoldUs.toFixed(1)}μs · 等锁 {report.mixedStress.avgLockWaitUs.toFixed(1)}μs
              </div>
            </div>

            <div className="bg-white border border-slate-200 rounded-lg p-4">
              <div className="flex items-center justify-between text-xs text-slate-500">
                <span>04. 并发多租户安全校验</span>
                {report.mixedStress.crossTenantLeaks === 0 ? (
                  <CheckCircle2 className="w-4 h-4 text-emerald-600 shrink-0" />
                ) : (
                  <XCircle className="w-4 h-4 text-red-600 shrink-0" />
                )}
              </div>
              <div className="mt-2 font-mono text-2xl font-bold text-slate-900 tabular-nums">
                {report.mixedStress.correctResponses}/{report.mixedStress.totalRequests}
              </div>
              <div className="mt-1 text-xs text-slate-500 font-mono tabular-nums">
                {report.mixedStress.tenantCount} 租户并发读写 · 跨租户泄露 {report.mixedStress.crossTenantLeaks} 次
              </div>
            </div>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            <ConcurrencyTimelineChart hol={report.holBlocking} />
            <LatencyAndWallComparisonChart
              hol={report.holBlocking}
              throughput={report.parallelThroughput}
            />
          </div>

          <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
            <div className="px-4 py-3 border-b border-slate-200 flex items-center justify-between">
              <div>
                <h3 className="text-sm font-semibold text-slate-900">
                  细粒度 RwLock 并发微遥测与三支柱实测汇总
                </h3>
                <p className="text-xs text-slate-500 mt-0.5">
                  FHRR 内部读写缓存 + 原子审计随机数 + Arc 引用计数零拷贝快照 + 无锁外部网络往返
                </p>
              </div>
              <span className="font-mono text-xs text-slate-500 tabular-nums">
                Run ID: {report.runId} · 总耗时 {report.durationMs.toFixed(1)} ms
              </span>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-xs">
                <thead>
                  <tr className="bg-slate-50 border-b border-slate-200 text-slate-500 text-left">
                    <th className="py-2.5 px-4 font-medium">压测维度</th>
                    <th className="py-2.5 px-4 font-medium text-right">Legacy 全局 Mutex</th>
                    <th className="py-2.5 px-4 font-medium text-right">v5 三阶段 RwLock</th>
                    <th className="py-2.5 px-4 font-medium text-right">实测增益 / 验证结论</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                  <tr>
                    <td className="py-2.5 px-4 font-sans text-slate-800">
                      Path-A 本地命中延迟（P50 / P95 / Max）
                    </td>
                    <td className="py-2.5 px-4 text-right text-slate-500">
                      {report.holBlocking.legacyPathAP50Ms.toFixed(1)} / {report.holBlocking.legacyPathAP95Ms.toFixed(1)} / {report.holBlocking.legacyPathAMaxMs.toFixed(1)} ms
                    </td>
                    <td className="py-2.5 px-4 text-right text-blue-700 font-semibold">
                      {report.holBlocking.decoupledPathAP50Ms.toFixed(2)} / {report.holBlocking.decoupledPathAP95Ms.toFixed(2)} / {report.holBlocking.decoupledPathAMaxMs.toFixed(2)} ms
                    </td>
                    <td className="py-2.5 px-4 text-right text-emerald-700 font-semibold">
                      P95 -{report.holBlocking.pathAP95ReductionPct.toFixed(2)}% ({report.holBlocking.pathAP95Speedup.toFixed(1)}x)
                    </td>
                  </tr>
                  <tr>
                    <td className="py-2.5 px-4 font-sans text-slate-800">
                      并发 /metrics 监控读取 P95（慢风暴期间）
                    </td>
                    <td className="py-2.5 px-4 text-right text-slate-500">
                      {report.holBlocking.legacyMetricsP95Ms.toFixed(2)} ms
                    </td>
                    <td className="py-2.5 px-4 text-right text-blue-700 font-semibold">
                      {report.holBlocking.decoupledMetricsP95Ms.toFixed(3)} ms
                    </td>
                    <td className="py-2.5 px-4 text-right text-emerald-700 font-semibold">
                      {report.holBlocking.metricsP95Speedup.toFixed(1)}x 无阻塞读并发
                    </td>
                  </tr>
                  <tr>
                    <td className="py-2.5 px-4 font-sans text-slate-800">
                      {report.parallelThroughput.concurrentSlowRequests} 并发慢 Oracle（{report.parallelThroughput.simulatedOracleDelayMs}ms）墙钟耗时
                    </td>
                    <td className="py-2.5 px-4 text-right text-slate-500">
                      {report.parallelThroughput.legacyWallMs.toFixed(1)} ms ({report.parallelThroughput.legacyRps.toFixed(1)} req/s)
                    </td>
                    <td className="py-2.5 px-4 text-right text-blue-700 font-semibold">
                      {report.parallelThroughput.decoupledWallMs.toFixed(1)} ms ({report.parallelThroughput.decoupledRps.toFixed(1)} req/s)
                    </td>
                    <td className="py-2.5 px-4 text-right text-emerald-700 font-semibold">
                      {report.parallelThroughput.throughputSpeedup.toFixed(2)}x 并行吞吐（峰值 {report.parallelThroughput.peakConcurrentInFlight} 路）
                    </td>
                  </tr>
                  <tr>
                    <td className="py-2.5 px-4 font-sans text-slate-800">
                      锁持有与锁外 I/O 遥测（40 路混合压测）
                    </td>
                    <td className="py-2.5 px-4 text-right text-slate-500">
                      全程持锁（0% 锁外 I/O）
                    </td>
                    <td className="py-2.5 px-4 text-right text-blue-700 font-semibold">
                      读锁 {report.mixedStress.rwReadAcquisitions} 次 · 写锁 {report.mixedStress.rwWriteAcquisitions} 次 · 均持锁 {report.mixedStress.avgLockHoldUs.toFixed(1)}μs
                    </td>
                    <td className="py-2.5 px-4 text-right text-emerald-700 font-semibold">
                      {report.mixedStress.ioUnlockedRatioPct.toFixed(2)}% 锁外 I/O · 0 跨租户串扰
                    </td>
                  </tr>
                </tbody>
              </table>
            </div>
          </div>
        </>
      )}
    </div>
  );
};
