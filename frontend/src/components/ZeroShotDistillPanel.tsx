import React, { useEffect, useState } from 'react';
import { CheckCircle2, Play, RotateCw, XCircle } from 'lucide-react';
import { edkvmApi } from '../api/client';
import type {
  ZeroShotBenchmarkReport,
  ZeroShotDomainSummary,
} from '../types/edkvm';

function formatRouteShort(route: string): string {
  switch (route) {
    case 'LOCAL_DIRECT':
      return 'LOCAL_DIRECT';
    case 'SURGICAL_PATCH':
      return 'SURGICAL_PATCH';
    default:
      return 'FULL_ORACLE';
  }
}

function formatCutoffSource(source: string): string {
  switch (source) {
    case 'oracle_explicit_rule':
      return '神谕规则自动提取';
    case 'oracle_decision_boundary':
      return '决策翻转中点推断';
    default:
      return '时序因果原型';
  }
}

function DomainComparisonChart({ domains }: { domains: ZeroShotDomainSummary[] }) {
  const width = 620;
  const height = 228;
  const padL = 44;
  const padR = 16;
  const padT = 20;
  const padB = 42;
  const innerW = width - padL - padR;
  const innerH = height - padT - padB;

  const groupW = innerW / Math.max(1, domains.length);
  const barW = 20;
  const yOf = (val: number) => padT + (1 - Math.max(0, Math.min(1, val))) * innerH;

  return (
    <div className="bg-white border border-slate-200 rounded-lg p-4">
      <div className="flex flex-wrap items-baseline justify-between gap-2 mb-3">
        <div>
          <h3 className="text-sm font-semibold text-slate-900">
            4 大未见垂直域：v2 规则基线 vs. v3 零样本神经符号准确率对比
          </h3>
          <p className="text-xs text-slate-500 mt-0.5">
            医疗分诊、商事合同、冷链质检、微电网调度均零手写正则，对比同义复用与陷阱防御综合通过率
          </p>
        </div>
        <div className="flex items-center gap-4 text-xs font-mono">
          <span className="text-slate-500">■ v2 规则基线</span>
          <span className="text-blue-700 font-semibold">■ v3 零样本 + 蒸馏</span>
        </div>
      </div>

      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="w-full h-[228px]"
        role="img"
        aria-label="Comparison of v2 rule-only baseline versus v3 zero-shot neuro-symbolic accuracy across four unseen domains"
      >
        {[1.0, 0.75, 0.5, 0.25, 0.0].map((tick) => {
          const y = yOf(tick);
          return (
            <g key={tick}>
              <line x1={padL} y1={y} x2={width - padR} y2={y} stroke="#E2E8F0" strokeWidth={1} />
              <text
                x={padL - 8}
                y={y + 3}
                textAnchor="end"
                className="font-mono text-[10px]"
                fill="#64748B"
              >
                {(tick * 100).toFixed(0)}%
              </text>
            </g>
          );
        })}

        {domains.map((d, idx) => {
          const centerX = padL + groupW * idx + groupW * 0.5;
          const v2Acc = d.totalCases > 0 ? d.v2Passed / d.totalCases : 0;
          const v3Acc = d.totalCases > 0 ? d.v3Passed / d.totalCases : 0;
          const yV2 = yOf(v2Acc);
          const yV3 = yOf(v3Acc);
          const baseY = padT + innerH;

          return (
            <g key={d.domainKey}>
              <rect
                x={centerX - barW - 4}
                y={yV2}
                width={barW}
                height={Math.max(2, baseY - yV2)}
                rx={2}
                fill="#94A3B8"
              />
              <text
                x={centerX - barW / 2 - 4}
                y={yV2 - 5}
                textAnchor="middle"
                className="font-mono text-[10px]"
                fill="#475569"
              >
                {(v2Acc * 100).toFixed(0)}%
              </text>

              <rect
                x={centerX + 4}
                y={yV3}
                width={barW}
                height={Math.max(2, baseY - yV3)}
                rx={2}
                fill="#1D4ED8"
              />
              <text
                x={centerX + barW / 2 + 4}
                y={yV3 - 5}
                textAnchor="middle"
                className="font-mono text-[10px] font-semibold"
                fill="#1D4ED8"
              >
                {(v3Acc * 100).toFixed(0)}%
              </text>

              <text
                x={centerX}
                y={baseY + 16}
                textAnchor="middle"
                className="text-[11px] font-medium"
                fill="#0F172A"
              >
                {d.domainLabel}
              </text>
              <text
                x={centerX}
                y={baseY + 30}
                textAnchor="middle"
                className="font-mono text-[9.5px]"
                fill="#64748B"
              >
                误命中 {Math.round(d.v2FalseHitRate * 100)}% → {Math.round(d.v3FalseHitRate * 100)}%
              </text>
            </g>
          );
        })}
      </svg>
    </div>
  );
}

export const ZeroShotDistillPanel: React.FC = () => {
  const [report, setReport] = useState<ZeroShotBenchmarkReport | null>(null);
  const [isRunning, setIsRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [domainFilter, setDomainFilter] = useState<string>('all');

  const execute = async () => {
    setIsRunning(true);
    setError(null);
    try {
      const res = await edkvmApi.runZeroShotBenchmark();
      setReport(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : '零样本神经符号实测执行失败');
    } finally {
      setIsRunning(false);
    }
  };

  useEffect(() => {
    void execute();
  }, []);

  const filteredCases = report
    ? domainFilter === 'all'
      ? report.cases
      : report.cases.filter((c) => c.domainKey === domainFilter)
    : [];

  return (
    <div className="space-y-5">
      <div className="bg-white border border-slate-200 rounded-lg p-5 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
        <div className="min-w-0">
          <div className="flex items-center gap-2">
            <h2 className="text-base font-semibold text-slate-900">
              v3 零样本神经符号提取 + 在线神谕原型蒸馏实测
            </h2>
            {report && (
              <span
                className={`text-xs font-mono font-semibold ${
                  report.allPassed ? 'text-emerald-700' : 'text-red-700'
                }`}
              >
                {report.allPassed ? 'ALL PASS' : 'NEEDS REVIEW'}
              </span>
            )}
          </div>
          <p className="text-xs text-slate-500 mt-1">
            摆脱手写领域正则：使用通用极性/数值/因果神经符号原语 + Bochner RFF 环面核 + 在线神谕阈值蒸馏，在 4 个零规则未见领域与 v2 同台盲测。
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
          {isRunning ? '正在执行零样本对比...' : '重新运行零样本实测'}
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
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
          {[1, 2, 3, 4].map((n) => (
            <div
              key={n}
              className="bg-white border border-slate-200 rounded-lg p-4 h-24 animate-pulse"
            />
          ))}
        </div>
      )}

      {report && (
        <>
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
            <div className="bg-white border border-slate-200 rounded-lg p-4">
              <div className="text-xs text-slate-500">未见域综合准确率（24 题）</div>
              <div className="mt-1.5 flex items-baseline gap-2 font-mono tabular-nums">
                <span className="text-sm text-slate-400 line-through">
                  {(report.v2Accuracy * 100).toFixed(1)}%
                </span>
                <span className="text-2xl font-bold text-blue-700">
                  {(report.v3Accuracy * 100).toFixed(1)}%
                </span>
              </div>
              <div className="mt-1 text-xs text-slate-500 font-mono tabular-nums">
                4 大未见域 · 耗时 {report.durationMs.toFixed(1)} ms
              </div>
            </div>

            <div className="bg-white border border-slate-200 rounded-lg p-4">
              <div className="text-xs text-slate-500">同义改写零样本召回率</div>
              <div className="mt-1.5 flex items-baseline gap-2 font-mono tabular-nums">
                <span className="text-sm text-slate-400 line-through">
                  {(report.v2ParaphraseRecall * 100).toFixed(1)}%
                </span>
                <span className="text-2xl font-bold text-emerald-700">
                  {(report.v3ParaphraseRecall * 100).toFixed(1)}%
                </span>
              </div>
              <div className="mt-1 text-xs text-slate-500 font-mono tabular-nums">
                Token 实测节省 {(report.v3TokenSavingsRatio * 100).toFixed(1)}%
              </div>
            </div>

            <div className="bg-white border border-slate-200 rounded-lg p-4">
              <div className="text-xs text-slate-500">极性/数值/因果陷阱误命中</div>
              <div className="mt-1.5 flex flex-wrap items-baseline gap-x-3 gap-y-1 font-mono tabular-nums">
                <span className="text-xs text-red-600 font-semibold">
                  v2: {report.v2FalseHits} 次 ({(report.v2FalseHitRate * 100).toFixed(1)}%)
                </span>
                <span className="text-2xl font-bold text-emerald-700">
                  v3: {report.v3FalseHits} 次
                </span>
              </div>
              <div className="mt-1 text-xs text-slate-500 font-mono tabular-nums">
                防御成功率 {((1 - report.v3FalseHitRate) * 100).toFixed(1)}%
              </div>
            </div>

            <div className="bg-white border border-slate-200 rounded-lg p-4">
              <div className="text-xs text-slate-500">在线自动蒸馏原型 / 阈值</div>
              <div className="mt-1.5 flex items-baseline gap-2 font-mono tabular-nums">
                <span className="text-2xl font-bold text-slate-900">
                  {report.distilledPrototypeCount}
                </span>
                <span className="text-xs text-slate-500">
                  个原型 · {report.learnedCutoffCount} 条数值红线
                </span>
              </div>
              <div className="mt-1 text-xs text-slate-500 font-mono tabular-nums">
                由 {report.seedQueries} 次神谕回答自动蒸馏
              </div>
            </div>
          </div>

          <div className="grid grid-cols-1 xl:grid-cols-12 gap-5">
            <div className="xl:col-span-6">
              <DomainComparisonChart domains={report.byDomain} />
            </div>

            <div className="xl:col-span-6 bg-white border border-slate-200 rounded-lg overflow-hidden flex flex-col">
              <div className="px-4 py-3 border-b border-slate-200 flex items-center justify-between gap-2">
                <div>
                  <h3 className="text-sm font-semibold text-slate-900">
                    在线蒸馏原型库（零手写领域正则）
                  </h3>
                  <p className="text-xs text-slate-500 mt-0.5">
                    由神谕首答自动抽取的 RFF 概念原型、数值边界红线与有序因果步骤锚点
                  </p>
                </div>
                <span className="text-xs font-mono text-slate-500 tabular-nums shrink-0">
                  {report.distilledPrototypes.length} prototypes
                </span>
              </div>

              <div className="overflow-x-auto max-h-[268px] overflow-y-auto">
                <table className="w-full text-left border-collapse">
                  <thead className="sticky top-0 bg-slate-50 border-b border-slate-200 text-[11px] uppercase tracking-wider text-slate-500">
                    <tr>
                      <th className="py-2 px-3 font-medium">原型 ID</th>
                      <th className="py-2 px-3 font-medium">自动语义摘要</th>
                      <th className="py-2 px-3 font-medium">蒸馏边界 / 因果序</th>
                      <th className="py-2 px-3 font-medium">来源</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 text-xs">
                    {report.distilledPrototypes.map((p) => (
                      <tr key={p.id} className="hover:bg-slate-50/70">
                        <td className="py-2 px-3 font-mono font-semibold text-blue-700 whitespace-nowrap">
                          {p.id}
                        </td>
                        <td className="py-2 px-3 text-slate-800 max-w-[160px] truncate" title={p.topAnchors.join(', ')}>
                          {p.label}
                        </td>
                        <td className="py-2 px-3 font-mono tabular-nums text-slate-700 whitespace-nowrap">
                          {p.learnedCutoff !== null
                            ? `${p.learnedCutoff} ${p.unit ?? ''}`.trim()
                            : p.causalSteps.length >= 2
                              ? `${p.causalSteps[0]} → ${p.causalSteps[1]}`
                              : '—'}
                        </td>
                        <td className="py-2 px-3 text-slate-500 whitespace-nowrap">
                          {formatCutoffSource(p.cutoffSource)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>

          <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
            <div className="px-4 py-3 border-b border-slate-200 flex flex-wrap items-center justify-between gap-3">
              <div>
                <h3 className="text-sm font-semibold text-slate-900">
                  24 项未见域同台盲测明细（v2 规则解析 vs. v3 零样本神经符号 + 在线蒸馏）
                </h3>
                <p className="text-xs text-slate-500 mt-0.5">
                  覆盖口语同义改写、同序因果改写、通用否定反转、数值红线跨越与因果时序倒置 5 类测试
                </p>
              </div>

              <div className="flex flex-wrap items-center gap-1 bg-slate-50 border border-slate-200 rounded-md p-0.5 text-xs">
                <button
                  type="button"
                  onClick={() => setDomainFilter('all')}
                  className={`px-2.5 py-1 rounded transition-colors cursor-pointer ${
                    domainFilter === 'all'
                      ? 'bg-white text-slate-900 font-semibold shadow-2xs'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  全部 ({report.totalCases})
                </button>
                {report.byDomain.map((d) => (
                  <button
                    key={d.domainKey}
                    type="button"
                    onClick={() => setDomainFilter(d.domainKey)}
                    className={`px-2.5 py-1 rounded transition-colors cursor-pointer ${
                      domainFilter === d.domainKey
                        ? 'bg-white text-slate-900 font-semibold shadow-2xs'
                        : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    {d.domainLabel} ({d.totalCases})
                  </button>
                ))}
              </div>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse">
                <thead className="bg-slate-50 border-b border-slate-200 text-[11px] uppercase tracking-wider text-slate-500">
                  <tr>
                    <th className="py-2.5 px-3 font-medium">用例</th>
                    <th className="py-2.5 px-3 font-medium">未见域 / 维度</th>
                    <th className="py-2.5 px-3 font-medium">测试查询</th>
                    <th className="py-2.5 px-3 font-medium">v2 规则基线</th>
                    <th className="py-2.5 px-3 font-medium">v3 零样本蒸馏路由</th>
                    <th className="py-2.5 px-3 font-medium">匹配原型 / 区间</th>
                    <th className="py-2.5 px-3 font-medium text-right">结果</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 text-xs">
                  {filteredCases.map((c) => (
                    <tr key={c.id} className="hover:bg-slate-50/70">
                      <td className="py-2.5 px-3 font-mono font-medium text-slate-700 whitespace-nowrap">
                        {c.id}
                      </td>
                      <td className="py-2.5 px-3 whitespace-nowrap">
                        <div className="font-medium text-slate-900">{c.domainLabel}</div>
                        <div className="text-[11px] text-slate-500">{c.kindLabel}</div>
                      </td>
                      <td className="py-2.5 px-3 text-slate-700 max-w-[300px]">
                        <div className="leading-relaxed">{c.query}</div>
                      </td>
                      <td className="py-2.5 px-3 font-mono whitespace-nowrap">
                        <div
                          className={
                            c.v2FalseHit
                              ? 'text-red-700 font-semibold'
                              : c.v2Passed
                                ? 'text-emerald-700'
                                : 'text-amber-700'
                          }
                        >
                          {formatRouteShort(c.v2Route)}
                        </div>
                        <div className="text-[11px] text-slate-500">
                          {c.v2FalseHit
                            ? '灾难误命中'
                            : c.v2Passed
                              ? '正确'
                              : '未召回'}
                        </div>
                      </td>
                      <td className="py-2.5 px-3 font-mono whitespace-nowrap">
                        <div
                          className={
                            c.v3Route === 'LOCAL_DIRECT'
                              ? 'text-blue-700 font-semibold'
                              : 'text-slate-700'
                          }
                        >
                          {formatRouteShort(c.v3Route)}
                        </div>
                        <div className="text-[11px] text-slate-500 tabular-nums">
                          {c.expectsLocalHit
                            ? `省 ${c.v3TokensSaved} tok`
                            : '安全拦截交神谕'}
                        </div>
                      </td>
                      <td className="py-2.5 px-3 font-mono text-[11px] text-slate-600 max-w-[200px] truncate" title={c.v3DistilledRegime ?? c.v3MatchedProto ?? ''}>
                        {c.v3DistilledRegime
                          ? c.v3DistilledRegime.replace('distilled::', '')
                          : c.v3MatchedProto ?? '—'}
                      </td>
                      <td className="py-2.5 px-3 text-right whitespace-nowrap">
                        {c.v3Passed ? (
                          <span className="inline-flex items-center gap-1 text-emerald-700 font-mono font-semibold">
                            <CheckCircle2 className="w-3.5 h-3.5" />
                            PASS
                          </span>
                        ) : (
                          <span className="inline-flex items-center gap-1 text-red-700 font-mono font-semibold">
                            <XCircle className="w-3.5 h-3.5" />
                            FAIL
                          </span>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </>
      )}
    </div>
  );
};
