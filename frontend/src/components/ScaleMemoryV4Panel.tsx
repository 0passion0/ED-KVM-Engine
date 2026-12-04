import React, { useEffect, useRef, useState } from 'react';
import { CheckCircle2, Play, RotateCw, XCircle } from 'lucide-react';
import { edkvmApi } from '../api/client';
import type {
  IndexScalePoint,
  OgpTrajectoryPoint,
  ScaleMemoryV4Report,
} from '../types/edkvm';

function OgpRetentionChart({ curve }: { curve: OgpTrajectoryPoint[] }) {
  const width = 620;
  const height = 236;
  const padL = 48;
  const padR = 18;
  const padT = 18;
  const padB = 34;
  const innerW = width - padL - padR;
  const innerH = height - padT - padB;

  const maxStep = Math.max(1, curve[curve.length - 1]?.taskStep ?? 12);
  const maxMse = Math.max(
    0.25,
    ...curve.map((p) => Math.max(p.plainTask0Mse, p.ogpTask0Mse))
  ) * 1.12;

  const xOf = (step: number) => padL + (step / maxStep) * innerW;
  const yOf = (mse: number) => padT + (1 - Math.min(1, Math.max(0, mse / maxMse))) * innerH;

  const plainPath = curve
    .map((p, i) => `${i === 0 ? 'M' : 'L'} ${xOf(p.taskStep).toFixed(1)} ${yOf(p.plainTask0Mse).toFixed(1)}`)
    .join(' ');
  const ogpPath = curve
    .map((p, i) => `${i === 0 ? 'M' : 'L'} ${xOf(p.taskStep).toFixed(1)} ${yOf(p.ogpTask0Mse).toFixed(1)}`)
    .join(' ');

  const ticks = [0, 0.25, 0.5, 0.75, 1.0].map((r) => maxMse * r);

  return (
    <div className="bg-white border border-slate-200 rounded-lg p-4">
      <div className="flex flex-wrap items-baseline justify-between gap-2 mb-3">
        <div>
          <h3 className="text-sm font-semibold text-slate-900">
            连续 12 项干扰任务下的 Task 0 遗忘曲线（MSE 越低越抗遗忘）
          </h3>
          <p className="text-xs text-slate-500 mt-0.5">
            HOPE 慢锚点 + Modified Gram-Schmidt 正交梯度投影（OGP）锁定历史主子空间
          </p>
        </div>
        <div className="flex items-center gap-4 text-xs font-mono">
          <span className="text-slate-500">— 普通 TTT 基线</span>
          <span className="text-blue-700 font-semibold">— HOPE + OGP</span>
        </div>
      </div>

      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="w-full h-[236px]"
        role="img"
        aria-label="Long-horizon forgetting curve comparing Plain TTT versus HOPE plus OGP across 12 sequential interfering tasks"
      >
        {ticks.map((val, idx) => {
          const y = yOf(val);
          return (
            <g key={idx}>
              <line x1={padL} y1={y} x2={width - padR} y2={y} stroke="#E2E8F0" strokeWidth={1} />
              <text
                x={padL - 8}
                y={y + 3}
                textAnchor="end"
                className="font-mono text-[10px]"
                fill="#64748B"
              >
                {val.toFixed(2)}
              </text>
            </g>
          );
        })}

        <path d={plainPath} fill="none" stroke="#94A3B8" strokeWidth={2} strokeDasharray="4 3" />
        <path d={ogpPath} fill="none" stroke="#1D4ED8" strokeWidth={2.5} />

        {curve.map((p) => (
          <g key={p.taskStep}>
            <circle cx={xOf(p.taskStep)} cy={yOf(p.plainTask0Mse)} r={2.6} fill="#94A3B8" />
            <circle cx={xOf(p.taskStep)} cy={yOf(p.ogpTask0Mse)} r={3} fill="#1D4ED8" />
            {p.taskStep % 2 === 0 && (
              <text
                x={xOf(p.taskStep)}
                y={padT + innerH + 16}
                textAnchor="middle"
                className="font-mono text-[10px]"
                fill="#64748B"
              >
                T{p.taskStep}
              </text>
            )}
          </g>
        ))}

        <text
          x={padL + innerW / 2}
          y={height - 4}
          textAnchor="middle"
          className="text-[10px]"
          fill="#64748B"
        >
          顺序写入的新任务数量（T0 巩固后持续写入 T1 ~ T12）
        </text>
      </svg>
    </div>
  );
}

function TorusIndexScaleChart({ curve }: { curve: IndexScalePoint[] }) {
  const width = 620;
  const height = 236;
  const padL = 52;
  const padR = 18;
  const padT = 18;
  const padB = 34;
  const innerW = width - padL - padR;
  const innerH = height - padT - padB;

  const maxVisited = Math.max(
    250,
    ...curve.map((p) => Math.max(p.linearVisited, p.hnswVisited))
  ) * 1.08;

  const groupW = innerW / Math.max(1, curve.length);
  const barW = 24;
  const yOf = (val: number) => padT + (1 - Math.min(1, Math.max(0, val / maxVisited))) * innerH;
  const baseY = padT + innerH;

  return (
    <div className="bg-white border border-slate-200 rounded-lg p-4">
      <div className="flex flex-wrap items-baseline justify-between gap-2 mb-3">
        <div>
          <h3 className="text-sm font-semibold text-slate-900">
            规模扩展对比：O(N) 线性扫描 vs. 环形 LSH + HNSW 候选访问量
          </h3>
          <p className="text-xs text-slate-500 mt-0.5">
            随着骨架条目从 250 增长至 2,000，Ring-LSH/HNSW 保持亚线性访问与高召回率
          </p>
        </div>
        <div className="flex items-center gap-4 text-xs font-mono">
          <span className="text-slate-500">■ O(N) 线性扫描</span>
          <span className="text-blue-700 font-semibold">■ Ring-LSH + HNSW</span>
        </div>
      </div>

      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="w-full h-[236px]"
        role="img"
        aria-label="Sub-linear scaling comparison of candidate visits between O(N) linear scan and Circular Torus LSH plus HNSW from 250 to 2000 entries"
      >
        {[0, 0.25, 0.5, 0.75, 1.0].map((r, idx) => {
          const val = maxVisited * r;
          const y = yOf(val);
          return (
            <g key={idx}>
              <line x1={padL} y1={y} x2={width - padR} y2={y} stroke="#E2E8F0" strokeWidth={1} />
              <text
                x={padL - 8}
                y={y + 3}
                textAnchor="end"
                className="font-mono text-[10px]"
                fill="#64748B"
              >
                {Math.round(val)}
              </text>
            </g>
          );
        })}

        {curve.map((pt, idx) => {
          const cx = padL + groupW * idx + groupW * 0.5;
          const yLin = yOf(pt.linearVisited);
          const yHnsw = yOf(pt.hnswVisited);
          return (
            <g key={pt.n}>
              <rect
                x={cx - barW - 4}
                y={yLin}
                width={barW}
                height={Math.max(2, baseY - yLin)}
                rx={2}
                fill="#94A3B8"
              />
              <text
                x={cx - barW / 2 - 4}
                y={yLin - 5}
                textAnchor="middle"
                className="font-mono text-[10px]"
                fill="#475569"
              >
                {Math.round(pt.linearVisited)}
              </text>

              <rect
                x={cx + 4}
                y={yHnsw}
                width={barW}
                height={Math.max(2, baseY - yHnsw)}
                rx={2}
                fill="#1D4ED8"
              />
              <text
                x={cx + barW / 2 + 4}
                y={yHnsw - 5}
                textAnchor="middle"
                className="font-mono text-[10px] font-semibold"
                fill="#1D4ED8"
              >
                {Math.round(pt.hnswVisited)}
              </text>

              <text
                x={cx}
                y={baseY + 15}
                textAnchor="middle"
                className="font-mono text-[10.5px] font-medium"
                fill="#0F172A"
              >
                N = {pt.n.toLocaleString()}
              </text>
              <text
                x={cx}
                y={baseY + 29}
                textAnchor="middle"
                className="font-mono text-[9.5px]"
                fill="#64748B"
              >
                Recall {pt.recallPct.toFixed(0)}% · {pt.hnswLatencyUs.toFixed(0)}μs
              </text>
            </g>
          );
        })}
      </svg>
    </div>
  );
}

export const ScaleMemoryV4Panel: React.FC = () => {
  const [report, setReport] = useState<ScaleMemoryV4Report | null>(null);
  const [isRunning, setIsRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const hasAutoRunRef = useRef(false);

  const execute = async () => {
    setIsRunning(true);
    setError(null);
    try {
      const res = await edkvmApi.runV4ScaleBenchmark();
      setReport(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'v4 嵌套记忆与大规模索引/WAL 实测执行失败');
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
              v4 嵌套记忆隔离（HOPE / Tenant LoRA / OGP）与大规模检索存储（Ring-LSH+HNSW / WAL）实测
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
            真实 Rust 引擎端到端压测：验证租户 LoRA 零串扰、12 任务连续写入 OGP 抗遗忘、2,000 条复数环面亚线性检索与 WAL 断电重放压缩。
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
          {isRunning ? '执行 v4 全链路实测中...' : '重新运行 v4 实测'}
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
          正在执行 4 大核心支柱压测（Tenant LoRA 隔离 · HOPE+OGP 12 任务抗遗忘 · N=2,000 Ring-LSH/HNSW · WAL 崩溃恢复）...
        </div>
      )}

      {report && (
        <>
          <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
            <div className="bg-white border border-slate-200 rounded-lg p-4">
              <div className="flex items-center justify-between text-xs text-slate-500">
                <span>01. 租户 LoRA 快权重隔离</span>
                {report.tenantLora.passed ? (
                  <CheckCircle2 className="w-4 h-4 text-emerald-600 shrink-0" />
                ) : (
                  <XCircle className="w-4 h-4 text-red-600 shrink-0" />
                )}
              </div>
              <div className="mt-2 font-mono text-2xl font-bold text-slate-900 tabular-nums">
                {report.tenantLora.loraMaxDrift.toFixed(6)}
              </div>
              <div className="mt-1 text-xs text-slate-500 font-mono tabular-nums">
                跨租户漂移 · 共享基线 {report.tenantLora.sharedMaxDrift.toFixed(3)} · 仅占 {report.tenantLora.adapterParamRatioPct}% 参数
              </div>
            </div>

            <div className="bg-white border border-slate-200 rounded-lg p-4">
              <div className="flex items-center justify-between text-xs text-slate-500">
                <span>02. HOPE + OGP 抗遗忘</span>
                {report.hopeOgp.passed ? (
                  <CheckCircle2 className="w-4 h-4 text-emerald-600 shrink-0" />
                ) : (
                  <XCircle className="w-4 h-4 text-red-600 shrink-0" />
                )}
              </div>
              <div className="mt-2 font-mono text-2xl font-bold text-blue-700 tabular-nums">
                -{report.hopeOgp.forgettingReductionPct.toFixed(2)}%
              </div>
              <div className="mt-1 text-xs text-slate-500 font-mono tabular-nums">
                Task 0 遗忘降幅 · Cos {report.hopeOgp.plainFinalCos.toFixed(2)} → {report.hopeOgp.ogpFinalCos.toFixed(2)}
              </div>
            </div>

            <div className="bg-white border border-slate-200 rounded-lg p-4">
              <div className="flex items-center justify-between text-xs text-slate-500">
                <span>03. 环形 LSH + HNSW (N={report.torusIndex.indexedEntries.toLocaleString()})</span>
                {report.torusIndex.passed ? (
                  <CheckCircle2 className="w-4 h-4 text-emerald-600 shrink-0" />
                ) : (
                  <XCircle className="w-4 h-4 text-red-600 shrink-0" />
                )}
              </div>
              <div className="mt-2 font-mono text-2xl font-bold text-slate-900 tabular-nums">
                {report.torusIndex.speedupRatio.toFixed(2)}x
              </div>
              <div className="mt-1 text-xs text-slate-500 font-mono tabular-nums">
                Top-1 召回 {report.torusIndex.top1RecallPct.toFixed(1)}% · 访问量 -{report.torusIndex.visitReductionPct.toFixed(1)}%
              </div>
            </div>

            <div className="bg-white border border-slate-200 rounded-lg p-4">
              <div className="flex items-center justify-between text-xs text-slate-500">
                <span>04. WAL 增量日志与断电重放</span>
                {report.walDurability.passed ? (
                  <CheckCircle2 className="w-4 h-4 text-emerald-600 shrink-0" />
                ) : (
                  <XCircle className="w-4 h-4 text-red-600 shrink-0" />
                )}
              </div>
              <div className="mt-2 font-mono text-2xl font-bold text-emerald-700 tabular-nums">
                -{report.walDurability.writeAmplificationReductionPct.toFixed(2)}%
              </div>
              <div className="mt-1 text-xs text-slate-500 font-mono tabular-nums">
                写放大降幅 · {report.walDurability.writeLatencySpeedup.toFixed(1)}x 写入提速 · {report.walDurability.actualRecoveredEntries}/{report.walDurability.expectedRecoveredEntries} 无损恢复
              </div>
            </div>
          </div>

          <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
            <OgpRetentionChart curve={report.hopeOgp.curve} />
            <TorusIndexScaleChart curve={report.torusIndex.scaleCurve} />
          </div>

          <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
            <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
              <div className="px-4 py-3 border-b border-slate-200 flex items-baseline justify-between gap-2">
                <div>
                  <h3 className="text-sm font-semibold text-slate-900">
                    支柱 1：多租户 Rank-{report.tenantLora.loraRank} LoRA 隔离实测（对抗租户连续冲击 {report.tenantLora.adversaryUpdates} 次）
                  </h3>
                  <p className="text-xs text-slate-500 mt-0.5">
                    共享 TTT 权重被噪声租户严重污染；独立租户 LoRA 适配器保持 0.000000 比特级零漂移
                  </p>
                </div>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-left border-collapse text-xs">
                  <thead>
                    <tr className="border-b border-slate-200 text-slate-500 bg-slate-50/60">
                      <th className="py-2.5 px-4 font-medium">租户命名空间</th>
                      <th className="py-2.5 px-3 font-medium text-right">共享 TTT (前 → 后)</th>
                      <th className="py-2.5 px-3 font-medium text-right">LoRA 隔离 (前 → 后)</th>
                      <th className="py-2.5 px-4 font-medium text-right">LoRA 最大漂移</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                    {report.tenantLora.tenants.map((row) => (
                      <tr key={row.tenantId} className="hover:bg-slate-50/50">
                        <td className="py-2.5 px-4 text-slate-900 font-medium">{row.tenantId}</td>
                        <td className="py-2.5 px-3 text-right text-slate-600">
                          {row.sharedMseBefore.toFixed(4)} →{' '}
                          <span className="text-red-700 font-semibold">
                            {row.sharedMseAfterAdversary.toFixed(4)}
                          </span>
                        </td>
                        <td className="py-2.5 px-3 text-right text-slate-600">
                          {row.loraMseBefore.toFixed(4)} →{' '}
                          <span className="text-emerald-700 font-semibold">
                            {row.loraMseAfterAdversary.toFixed(4)}
                          </span>
                        </td>
                        <td className="py-2.5 px-4 text-right text-emerald-700 font-semibold">
                          {row.loraMaxDrift.toFixed(6)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
              <div className="px-4 py-3 border-b border-slate-200 flex items-baseline justify-between gap-2">
                <div>
                  <h3 className="text-sm font-semibold text-slate-900">
                    支柱 4：WAL 增量日志 vs. 全量 JSON 覆盖写 + 崩溃尾截断恢复实测
                  </h3>
                  <p className="text-xs text-slate-500 mt-0.5">
                    连续 {report.walDurability.mutationCount} 次在线演化后强制注入损坏尾行并模拟进程断电重启，随后执行快照压缩
                  </p>
                </div>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-left border-collapse text-xs">
                  <thead>
                    <tr className="border-b border-slate-200 text-slate-500 bg-slate-50/60">
                      <th className="py-2.5 px-4 font-medium">持久化指标</th>
                      <th className="py-2.5 px-3 font-medium text-right">全量 JSON 覆盖写</th>
                      <th className="py-2.5 px-4 font-medium text-right">WAL 增量追加日志</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                    <tr>
                      <td className="py-2.5 px-4 font-sans text-slate-700">累计磁盘写入总量</td>
                      <td className="py-2.5 px-3 text-right text-slate-600">
                        {report.walDurability.fullJsonTotalKb.toLocaleString()} KB
                      </td>
                      <td className="py-2.5 px-4 text-right text-emerald-700 font-semibold">
                        {report.walDurability.walTotalKb.toLocaleString()} KB (-{report.walDurability.writeAmplificationReductionPct.toFixed(2)}%)
                      </td>
                    </tr>
                    <tr>
                      <td className="py-2.5 px-4 font-sans text-slate-700">单次演化落盘耗时</td>
                      <td className="py-2.5 px-3 text-right text-slate-600">
                        {report.walDurability.fullJsonAvgWriteMs.toFixed(2)} ms
                      </td>
                      <td className="py-2.5 px-4 text-right text-blue-700 font-semibold">
                        {report.walDurability.walAvgAppendMs.toFixed(2)} ms ({report.walDurability.writeLatencySpeedup.toFixed(1)}x 加速)
                      </td>
                    </tr>
                    <tr>
                      <td className="py-2.5 px-4 font-sans text-slate-700">断电重放恢复条目 / 重放记录</td>
                      <td className="py-2.5 px-3 text-right text-slate-400">全量快照依赖</td>
                      <td className="py-2.5 px-4 text-right text-emerald-700 font-semibold">
                        {report.walDurability.actualRecoveredEntries}/{report.walDurability.expectedRecoveredEntries} 条 ({report.walDurability.replayedWalRecords} WAL)
                      </td>
                    </tr>
                    <tr>
                      <td className="py-2.5 px-4 font-sans text-slate-700">半写损坏尾行跳过 / 压缩后 WAL</td>
                      <td className="py-2.5 px-3 text-right text-slate-400">—</td>
                      <td className="py-2.5 px-4 text-right text-slate-900">
                        安全跳过 {report.walDurability.corruptedTailLinesSkipped} 行 · 压缩归零 {report.walDurability.walBytesAfterCompaction} B
                      </td>
                    </tr>
                  </tbody>
                </table>
              </div>
            </div>
          </div>

          <div className="bg-white border border-slate-200 rounded-lg px-4 py-3 flex flex-wrap items-center justify-between gap-2 text-xs text-slate-500 font-mono tabular-nums">
            <span>
              Run ID: {report.runId} · 总耗时 {report.durationMs.toFixed(1)} ms · Torus 维数 D={report.torusIndex.torusDim}
            </span>
            <span>
              OGP 受保护正交基: {report.hopeOgp.ogpProtectedBasisCount} · 分区精确桶访问: {report.torusIndex.partitionedAvgVisited.toFixed(1)} ({report.torusIndex.partitionedSpeedupRatio.toFixed(1)}x)
            </span>
          </div>
        </>
      )}
    </div>
  );
};
