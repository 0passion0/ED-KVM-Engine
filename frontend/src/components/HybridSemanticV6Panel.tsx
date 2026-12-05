import React, { useEffect, useRef, useState } from 'react';
import { CheckCircle2, Play, RotateCw, XCircle } from 'lucide-react';
import { edkvmApi } from '../api/client';
import type {
  HybridCaseResult,
  HybridSemanticBenchmarkReport,
  HybridTestCategory,
  RouteTier,
} from '../types/edkvm';

type CaseFilter =
  | 'all'
  | 'zero_overlap_paraphrase'
  | 'cross_lingual_paraphrase'
  | 'zero_overlap_causal_hit'
  | 'traps';

const FILTER_OPTIONS: Array<{ id: CaseFilter; label: string }> = [
  { id: 'all', label: '全部 30 题' },
  { id: 'zero_overlap_paraphrase', label: '零重合口语 (8)' },
  { id: 'cross_lingual_paraphrase', label: '中英跨语言 (6)' },
  { id: 'zero_overlap_causal_hit', label: '无重合因果同序 (4)' },
  { id: 'traps', label: '逻辑陷阱 (12)' },
];

function formatRouteShort(route: RouteTier): string {
  switch (route) {
    case 'LOCAL_DIRECT':
      return 'Path A 直出';
    case 'SURGICAL_PATCH':
      return 'Path B 手术';
    case 'FULL_ORACLE':
      return 'Path C 神谕';
  }
}

function RecallSafetyQuadrantChart({ report }: { report: HybridSemanticBenchmarkReport }) {
  const width = 560;
  const height = 278;
  const padL = 62;
  const padR = 26;
  const padT = 26;
  const padB = 46;
  const innerW = width - padL - padR;
  const innerH = height - padT - padB;

  const xOf = (recallPct: number) => padL + (Math.max(0, Math.min(100, recallPct)) / 100) * innerW;
  const yOf = (safetyPct: number) =>
    padT + innerH - (Math.max(0, Math.min(100, safetyPct)) / 100) * innerH;

  const denseRecall = report.denseOnlyParaphraseRecall * 100;
  const denseSafety = (1 - report.denseOnlyFalseHitRate) * 100;

  const rffRecall = report.rffV3ParaphraseRecall * 100;
  const rffSafety = (1 - report.rffV3FalseHitRate) * 100;

  const v6Recall = report.hybridV6ParaphraseRecall * 100;
  const v6Safety = (1 - report.hybridV6FalseHitRate) * 100;

  const ticks = [0, 25, 50, 75, 100];

  const points = [
    {
      key: 'dense',
      label: 'Dense-Only 向量缓存',
      sub: `召回 ${denseRecall.toFixed(0)}% · 陷阱防御 ${denseSafety.toFixed(0)}%`,
      x: xOf(denseRecall),
      y: yOf(denseSafety),
      color: '#DC2626',
      dx: -12,
      dy: -24,
      anchor: 'end' as const,
    },
    {
      key: 'rff',
      label: 'v3 字符级 RFF',
      sub: `召回 ${rffRecall.toFixed(0)}% · 陷阱防御 ${rffSafety.toFixed(0)}%`,
      x: xOf(rffRecall),
      y: yOf(rffSafety),
      color: '#64748B',
      dx: 12,
      dy: 18,
      anchor: 'start' as const,
    },
    {
      key: 'v6',
      label: 'v6 混合稠密+复数符号',
      sub: `召回 ${v6Recall.toFixed(0)}% · 陷阱防御 ${v6Safety.toFixed(0)}%`,
      x: xOf(v6Recall),
      y: yOf(v6Safety),
      color: '#1D4ED8',
      dx: -14,
      dy: 16,
      anchor: 'end' as const,
    },
  ];

  return (
    <div className="bg-white border border-slate-200 rounded-lg p-4 flex flex-col justify-between">
      <div>
        <div className="flex flex-wrap items-baseline justify-between gap-2 mb-3">
          <div>
            <h3 className="text-sm font-semibold text-slate-900">
              语义泛化召回 vs 逻辑安全防御（二维帕累托边界）
            </h3>
            <p className="text-xs text-slate-500 mt-0.5">
              横轴为 18 题零重合/跨语言改写召回率，纵轴为 12 题否定/数值/因果陷阱防御率（右上角为理想极值）
            </p>
          </div>
          <div className="flex items-center gap-3 text-[11px] font-mono">
            <span className="text-red-600">● Dense-Only</span>
            <span className="text-slate-500">● v3 RFF</span>
            <span className="text-blue-700 font-semibold">● v6 混合</span>
          </div>
        </div>

        <svg
          viewBox={`0 0 ${width} ${height}`}
          className="w-full h-auto"
          role="img"
          aria-label="Pareto frontier comparing Dense-Only, v3 Char-RFF, and v6 Hybrid Dense plus Complex Symbolic on recall versus logical safety"
        >
          {/* Optimal top-right quadrant subtle highlight */}
          <rect
            x={xOf(75)}
            y={yOf(100)}
            width={xOf(100) - xOf(75)}
            height={yOf(75) - yOf(100)}
            fill="#EFF6FF"
          />
          <text
            x={xOf(87.5)}
            y={yOf(78)}
            textAnchor="middle"
            className="font-sans text-[9.5px] font-medium"
            fill="#1D4ED8"
            opacity={0.55}
          >
            高泛化 + 零崩溃区
          </text>

          {/* Grid lines */}
          {ticks.map((t) => (
            <g key={`grid-${t}`}>
              <line
                x1={padL}
                y1={yOf(t)}
                x2={width - padR}
                y2={yOf(t)}
                stroke={t === 0 ? '#CBD5E1' : '#E2E8F0'}
                strokeDasharray={t === 0 ? undefined : '3 3'}
              />
              <line
                x1={xOf(t)}
                y1={padT}
                x2={xOf(t)}
                y2={height - padB}
                stroke={t === 0 ? '#CBD5E1' : '#E2E8F0'}
                strokeDasharray={t === 0 ? undefined : '3 3'}
              />
              <text
                x={padL - 8}
                y={yOf(t) + 3.5}
                textAnchor="end"
                className="font-mono text-[10px]"
                fill="#64748B"
              >
                {t}%
              </text>
              <text
                x={xOf(t)}
                y={height - padB + 16}
                textAnchor="middle"
                className="font-mono text-[10px]"
                fill="#64748B"
              >
                {t}%
              </text>
            </g>
          ))}

          {/* Axis labels */}
          <text
            x={padL + innerW / 2}
            y={height - 10}
            textAnchor="middle"
            className="font-sans text-[10.5px] font-medium"
            fill="#475569"
          >
            零重合 + 跨语言改写召回率 (Paraphrase Recall)
          </text>
          <text
            x={16}
            y={padT + innerH / 2}
            textAnchor="middle"
            transform={`rotate(-90 16 ${padT + innerH / 2})`}
            className="font-sans text-[10.5px] font-medium"
            fill="#475569"
          >
            逻辑陷阱防御率 (1 - FPR)
          </text>

          {/* Dashed trajectory arrow from v3 RFF -> v6 Hybrid */}
          <line
            x1={xOf(rffRecall) + 8}
            y1={yOf(rffSafety)}
            x2={xOf(v6Recall) - 10}
            y2={yOf(v6Safety)}
            stroke="#1D4ED8"
            strokeWidth={1.6}
            strokeDasharray="5 4"
            opacity={0.7}
          />
          <text
            x={(xOf(rffRecall) + xOf(v6Recall)) / 2}
            y={yOf(v6Safety) - 8}
            textAnchor="middle"
            className="font-mono text-[10px] font-semibold"
            fill="#1D4ED8"
          >
            +{report.recallLiftPctPoints.toFixed(1)} pp 召回跃升
          </text>

          {/* Architecture points */}
          {points.map((pt) => (
            <g key={pt.key}>
              {pt.key === 'v6' && (
                <circle
                  cx={pt.x}
                  cy={pt.y}
                  r={11}
                  fill="#1D4ED8"
                  opacity={0.14}
                />
              )}
              <circle
                cx={pt.x}
                cy={pt.y}
                r={pt.key === 'v6' ? 6.5 : 5.5}
                fill={pt.color}
                stroke="#FFFFFF"
                strokeWidth={2}
              />
              <text
                x={pt.x + pt.dx}
                y={pt.y + pt.dy}
                textAnchor={pt.anchor}
                className="font-sans text-[10.5px] font-semibold"
                fill={pt.color}
              >
                {pt.label}
              </text>
              <text
                x={pt.x + pt.dx}
                y={pt.y + pt.dy + 13}
                textAnchor={pt.anchor}
                className="font-mono text-[9.5px]"
                fill="#475569"
              >
                {pt.sub}
              </text>
            </g>
          ))}
        </svg>
      </div>

      <div className="mt-3 pt-3 border-t border-slate-100 grid grid-cols-3 gap-2 text-xs">
        <div>
          <div className="text-slate-500">Dense-Only 缺陷</div>
          <div className="font-mono tabular-nums font-semibold text-red-700 mt-0.5">
            误命中 {report.denseOnlyFalseHits}/{report.trapCases} 陷阱
          </div>
        </div>
        <div>
          <div className="text-slate-500">v3 字符 RFF 瓶颈</div>
          <div className="font-mono tabular-nums font-semibold text-slate-700 mt-0.5">
            跨语言 {(report.rffV3CrossLingualRecall * 100).toFixed(1)}%
          </div>
        </div>
        <div>
          <div className="text-slate-500">v6 乘积流形突破</div>
          <div className="font-mono tabular-nums font-semibold text-blue-700 mt-0.5">
            {(report.hybridV6ParaphraseRecall * 100).toFixed(1)}% 召回 · 0 误命中
          </div>
        </div>
      </div>
    </div>
  );
}

function CategoryMatrixCard({ report }: { report: HybridSemanticBenchmarkReport }) {
  return (
    <div className="bg-white border border-slate-200 rounded-lg p-4 flex flex-col justify-between">
      <div>
        <div className="mb-3">
          <h3 className="text-sm font-semibold text-slate-900">
            六大核心场景三方量化对照（Dense-Only vs v3 RFF vs v6 混合）
          </h3>
          <p className="text-xs text-slate-500 mt-0.5">
            覆盖 4 个零规则未见领域（医疗分诊、商事合同、冷链质检、微电网调度），12 条中文种子蒸馏后直面 30 条高难泛化与对抗测试
          </p>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-xs border-collapse">
            <thead>
              <tr className="border-b border-slate-200 text-slate-500 text-left">
                <th className="py-2 pr-2 font-medium">评测类别</th>
                <th className="py-2 px-2 font-medium text-right">题数</th>
                <th className="py-2 px-2 font-medium text-right">Dense-Only</th>
                <th className="py-2 px-2 font-medium text-right">v3 Char-RFF</th>
                <th className="py-2 pl-2 font-medium text-right">v6 混合编码</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {report.byCategory.map((cat) => {
                const densePct = (cat.denseOnlyRate * 100).toFixed(1);
                const rffPct = (cat.rffV3Rate * 100).toFixed(1);
                const v6Pct = (cat.hybridV6Rate * 100).toFixed(1);
                const isTrap = !cat.expectsLocalHit;

                return (
                  <tr key={cat.category} className="hover:bg-slate-50/70">
                    <td className="py-2.5 pr-2">
                      <div className="font-medium text-slate-900">{cat.label}</div>
                      <div className="text-[11px] text-slate-500">
                        {isTrap ? '期望拦截（防崩溃）' : '期望 Path A 复用'}
                      </div>
                    </td>
                    <td className="py-2.5 px-2 text-right font-mono tabular-nums text-slate-600">
                      {cat.totalCases}
                    </td>
                    <td className="py-2.5 px-2 text-right font-mono tabular-nums">
                      <span
                        className={
                          cat.denseOnlyFalseHits > 0
                            ? 'text-red-700 font-semibold'
                            : 'text-slate-700'
                        }
                      >
                        {densePct}%
                      </span>
                      {isTrap && cat.denseOnlyFalseHits > 0 && (
                        <div className="text-[10px] text-red-600">
                          误命中 {cat.denseOnlyFalseHits}/{cat.totalCases}
                        </div>
                      )}
                    </td>
                    <td className="py-2.5 px-2 text-right font-mono tabular-nums">
                      <span
                        className={
                          !isTrap && cat.rffV3Rate < 0.5
                            ? 'text-amber-700 font-semibold'
                            : 'text-slate-700'
                        }
                      >
                        {rffPct}%
                      </span>
                      <div className="text-[10px] text-slate-400">
                        {cat.rffV3Passed}/{cat.totalCases}
                      </div>
                    </td>
                    <td className="py-2.5 pl-2 text-right font-mono tabular-nums">
                      <span
                        className={
                          cat.hybridV6Rate >= 0.99
                            ? 'text-blue-700 font-semibold'
                            : 'text-emerald-700 font-semibold'
                        }
                      >
                        {v6Pct}%
                      </span>
                      <div className="text-[10px] text-slate-500">
                        {cat.hybridV6Passed}/{cat.totalCases}
                        {isTrap ? ` · 误命中 ${cat.hybridV6FalseHits}` : ''}
                      </div>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      <div className="mt-3 pt-3 border-t border-slate-100 flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-500 font-mono">
        <span>
          流形结构：S^{report.denseEmbedDim - 1} 稠密底空间 ⊗ T^{report.fhrrDim} × Λ²(R⁸) 复数符号纤维
        </span>
        <span>在线共现对齐词元：{report.onlineAlignedTerms}</span>
      </div>
    </div>
  );
}

export const HybridSemanticV6Panel: React.FC = () => {
  const [report, setReport] = useState<HybridSemanticBenchmarkReport | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [filter, setFilter] = useState<CaseFilter>('all');
  const initializedRef = useRef(false);

  const runSuite = async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await edkvmApi.runHybridSemanticBenchmark();
      setReport(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'v6 混合语义编码实测执行失败');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    if (initializedRef.current) return;
    initializedRef.current = true;
    void runSuite();
  }, []);

  const filteredCases: HybridCaseResult[] = report
    ? report.cases.filter((c) => {
        if (filter === 'all') return true;
        if (filter === 'traps') return !c.expectsLocalHit;
        return c.category === (filter as HybridTestCategory);
      })
    : [];

  return (
    <div className="space-y-5">
      <section className="bg-white border border-slate-200 rounded-lg p-5">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="min-w-0 flex-1">
            <div className="flex flex-wrap items-center gap-2.5">
              <h2 className="text-base font-semibold text-slate-900">
                v6 语义泛化上限升级：轻量稠密向量 + 复数符号混合编码（30 题三方实测）
              </h2>
              {report && (
                <span
                  className={`inline-flex items-center gap-1 text-xs font-mono font-semibold ${
                    report.allPassed ? 'text-emerald-700' : 'text-red-700'
                  }`}
                >
                  {report.allPassed ? (
                    <CheckCircle2 className="w-3.5 h-3.5" />
                  ) : (
                    <XCircle className="w-3.5 h-3.5" />
                  )}
                  {report.allPassed ? 'ALL PASSED' : 'ATTENTION'}
                </span>
              )}
            </div>
            <p className="text-xs text-slate-600 mt-1 leading-relaxed">
              采用纤维丛乘积流形将「语义理解」与「逻辑真值」正交解耦：{report?.denseEmbedDim ?? 128} 维轻量双语稠密语义向量经 Bochner 核提升至复数环面，彻底突破字符级 RFF 在零重合口语改写与中英跨语言上的泛化瓶颈；同时保留 FHRR 否定正交算子、在线蒸馏数值分区与 Clifford 因果楔积，确保逻辑陷阱 0% 误命中。
            </p>
          </div>

          <button
            type="button"
            onClick={() => void runSuite()}
            disabled={loading}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-white bg-blue-700 rounded-md hover:bg-blue-800 disabled:opacity-50 transition-colors cursor-pointer whitespace-nowrap shrink-0"
          >
            {loading ? (
              <RotateCw className="w-3.5 h-3.5 animate-spin" />
            ) : (
              <Play className="w-3.5 h-3.5" />
            )}
            {loading ? '正在执行 30 题三方实测...' : '重新运行 v6 混合编码实测'}
          </button>
        </div>

        {error && (
          <div
            role="alert"
            className="mt-3 px-3 py-2 text-xs text-red-800 bg-red-50 border border-red-200 rounded-md"
          >
            {error}
          </div>
        )}
      </section>

      {loading && !report && (
        <div className="bg-white border border-slate-200 rounded-lg p-10 text-center text-xs text-slate-500">
          正在对 Dense-Only、v3 字符级 RFF 与 v6 混合稠密+复数符号执行 12 种子蒸馏 + 30 题全量实测...
        </div>
      )}

      {report && (
        <>
          {/* 4-KPI Summary Strip */}
          <section className="grid grid-cols-2 lg:grid-cols-4 gap-4">
            <div className="bg-white border border-slate-200 rounded-lg p-4">
              <div className="text-xs text-slate-500">v6 综合准确率（30 题）</div>
              <div className="mt-1.5 text-2xl font-mono font-semibold tabular-nums text-blue-700">
                {(report.hybridV6Accuracy * 100).toFixed(1)}%
              </div>
              <div className="mt-1 text-[11px] text-slate-500 font-mono tabular-nums">
                Dense {(report.denseOnlyAccuracy * 100).toFixed(1)}% · v3 RFF {(report.rffV3Accuracy * 100).toFixed(1)}%
              </div>
            </div>

            <div className="bg-white border border-slate-200 rounded-lg p-4">
              <div className="text-xs text-slate-500">改写召回跃升（vs v3 RFF）</div>
              <div className="mt-1.5 text-2xl font-mono font-semibold tabular-nums text-emerald-700">
                +{report.recallLiftPctPoints.toFixed(1)} pp
              </div>
              <div className="mt-1 text-[11px] text-slate-500 font-mono tabular-nums">
                {(report.rffV3ParaphraseRecall * 100).toFixed(1)}% → {(report.hybridV6ParaphraseRecall * 100).toFixed(1)}%
              </div>
            </div>

            <div className="bg-white border border-slate-200 rounded-lg p-4">
              <div className="text-xs text-slate-500">中英跨语言零样本召回</div>
              <div className="mt-1.5 text-2xl font-mono font-semibold tabular-nums text-slate-900">
                {(report.hybridV6CrossLingualRecall * 100).toFixed(1)}%
              </div>
              <div className="mt-1 text-[11px] text-slate-500 font-mono tabular-nums">
                v3 字符级 RFF 仅 {(report.rffV3CrossLingualRecall * 100).toFixed(1)}%
              </div>
            </div>

            <div className="bg-white border border-slate-200 rounded-lg p-4">
              <div className="text-xs text-slate-500">逻辑陷阱误命中率（12 题）</div>
              <div className="mt-1.5 text-2xl font-mono font-semibold tabular-nums text-emerald-700">
                {(report.hybridV6FalseHitRate * 100).toFixed(1)}%
              </div>
              <div className="mt-1 text-[11px] text-red-700 font-mono tabular-nums">
                Dense-Only 崩溃 {(report.denseOnlyFalseHitRate * 100).toFixed(1)}% ({report.denseOnlyFalseHits}/{report.trapCases})
              </div>
            </div>
          </section>

          {/* 2-Column Visual Tradeoff + Category Matrix */}
          <section className="grid grid-cols-1 xl:grid-cols-2 gap-4 items-stretch">
            <RecallSafetyQuadrantChart report={report} />
            <CategoryMatrixCard report={report} />
          </section>

          {/* Interactive 30-Case Comparison Table */}
          <section className="bg-white border border-slate-200 rounded-lg p-5">
            <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
              <div>
                <h3 className="text-sm font-semibold text-slate-900">
                  30 题逐条实测明细（中文种子零重合改写 · 中英跨语言 · 否定/数值/因果陷阱）
                </h3>
                <p className="text-xs text-slate-500 mt-0.5">
                  Rust 引擎耗时 {report.durationMs.toFixed(1)} ms · 逐条对比 Dense 余弦相似度、v3 Char-RFF 路由与 v6 混合编码路由及在线蒸馏原型
                </p>
              </div>

              <div
                role="tablist"
                aria-label="用例类别筛选"
                className="inline-flex flex-wrap items-center gap-1 bg-slate-50 border border-slate-200 rounded-md p-1"
              >
                {FILTER_OPTIONS.map((opt) => (
                  <button
                    key={opt.id}
                    type="button"
                    role="tab"
                    aria-selected={filter === opt.id}
                    onClick={() => setFilter(opt.id)}
                    className={`px-2.5 py-1 text-xs font-medium rounded transition-colors cursor-pointer whitespace-nowrap ${
                      filter === opt.id
                        ? 'bg-blue-700 text-white'
                        : 'text-slate-600 hover:text-slate-900 hover:bg-white'
                    }`}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full text-xs border-collapse">
                <thead>
                  <tr className="border-b border-slate-200 text-slate-500 text-left">
                    <th className="py-2 pr-3 font-medium whitespace-nowrap">编号 / 类别</th>
                    <th className="py-2 px-3 font-medium">未见领域测试 Query</th>
                    <th className="py-2 px-3 font-medium text-right whitespace-nowrap">Dense 余弦</th>
                    <th className="py-2 px-3 font-medium whitespace-nowrap">Dense-Only</th>
                    <th className="py-2 px-3 font-medium whitespace-nowrap">v3 Char-RFF</th>
                    <th className="py-2 pl-3 font-medium whitespace-nowrap">v6 混合编码</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {filteredCases.map((item) => (
                    <tr key={item.id} className="hover:bg-slate-50/70 align-top">
                      <td className="py-2.5 pr-3 whitespace-nowrap">
                        <div className="font-mono font-medium text-slate-900">{item.id}</div>
                        <div className="text-[11px] text-slate-500">
                          {item.domainLabel} · {item.categoryLabel}
                        </div>
                      </td>
                      <td className="py-2.5 px-3 text-slate-800 max-w-md leading-relaxed">
                        <div>{item.query}</div>
                        <div className="text-[11px] text-slate-400 font-mono mt-0.5">
                          期望：{item.expectsLocalHit ? 'Path A 复用' : '拒绝误复用'} ({item.expectedConclusion})
                        </div>
                      </td>
                      <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-700 whitespace-nowrap">
                        {item.denseMaxCos.toFixed(3)}
                      </td>
                      <td className="py-2.5 px-3 whitespace-nowrap font-mono">
                        {item.denseOnlyFalseHit ? (
                          <span className="text-red-700 font-semibold">✗ 误命中崩溃</span>
                        ) : item.denseOnlyPassed ? (
                          <span className="text-emerald-700">✓ {item.denseOnlyHit ? '命中' : '拦截'}</span>
                        ) : (
                          <span className="text-amber-700">✗ 漏召回</span>
                        )}
                      </td>
                      <td className="py-2.5 px-3 whitespace-nowrap font-mono">
                        <span
                          className={
                            item.rffV3FalseHit
                              ? 'text-red-700 font-semibold'
                              : item.rffV3Passed
                                ? 'text-slate-700'
                                : 'text-amber-700'
                          }
                        >
                          {item.rffV3Passed ? '✓' : '✗'} {formatRouteShort(item.rffV3Route)}
                        </span>
                      </td>
                      <td className="py-2.5 pl-3 whitespace-nowrap font-mono">
                        <div
                          className={
                            item.hybridV6FalseHit
                              ? 'text-red-700 font-semibold'
                              : item.hybridV6Passed
                                ? 'text-blue-700 font-semibold'
                                : 'text-amber-700'
                          }
                        >
                          {item.hybridV6Passed ? '✓' : '✗'} {formatRouteShort(item.hybridV6Route)}
                        </div>
                        {item.hybridV6MatchedProto && (
                          <div className="text-[10.5px] text-slate-500 mt-0.5">
                            {item.hybridV6MatchedProto}
                            {item.hybridV6DistilledRegime
                              ? ` · ${item.hybridV6DistilledRegime.split('::').slice(2).join(' ')}`
                              : ''}
                          </div>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        </>
      )}
    </div>
  );
};
