import React, { useEffect, useMemo, useState } from 'react';
import { Play, Search, ShieldCheck } from 'lucide-react';
import { edkvmApi } from '../api/client';
import type {
  ConfusionOutcome,
  PrecisionBenchmarkReport,
  PrecisionCaseGroup,
} from '../types/edkvm';

const GROUP_FILTERS: Array<{ id: 'all' | PrecisionCaseGroup; label: string }> = [
  { id: 'all', label: '全部 100 题' },
  { id: 'original', label: '原始问题 (20)' },
  { id: 'semantic_equivalent', label: '语义等价正例 (40)' },
  { id: 'hard_negative', label: '相似负例 (40)' },
];

function outcomeBadgeClass(outcome: ConfusionOutcome): string {
  if (outcome === 'TP') return 'text-emerald-700 font-semibold';
  if (outcome === 'TN') return 'text-blue-700 font-semibold';
  if (outcome === 'FP') return 'text-red-700 font-semibold';
  return 'text-amber-700 font-semibold';
}

export const PrecisionF1Panel: React.FC = () => {
  const [report, setReport] = useState<PrecisionBenchmarkReport | null>(null);
  const [isRunning, setIsRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [groupFilter, setGroupFilter] = useState<'all' | PrecisionCaseGroup>('all');
  const [searchTerm, setSearchTerm] = useState('');

  const runSuite = async () => {
    setIsRunning(true);
    setError(null);
    try {
      const data = await edkvmApi.runPrecisionBenchmark();
      setReport(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : '请求失败');
    } finally {
      setIsRunning(false);
    }
  };

  useEffect(() => {
    void runSuite();
  }, []);

  const filteredCases = useMemo(() => {
    if (!report) return [];
    return report.cases.filter((c) => {
      if (groupFilter !== 'all' && c.group !== groupFilter) return false;
      if (searchTerm.trim()) {
        const q = searchTerm.trim().toLowerCase();
        return c.question.toLowerCase().includes(q) || `#${c.index}`.includes(q);
      }
      return true;
    });
  }, [report, groupFilter, searchTerm]);

  return (
    <div className="space-y-6">
      <section className="bg-white border border-slate-200 rounded-lg p-5">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-3">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">
              20 种子知识库 · 100 题 Precision / Recall / F1 混淆矩阵 + 10 项极端压力场景实测
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              包含 20 条原始工程问答、40 条跨句式等价改写（expected_hit=true）、40 条同主题反义陷阱（expected_hit=false），以及 10 条数字/时间/主体/否定/版本/条件/指代/复合/关键词堆砌攻击。
            </p>
          </div>
          <button
            type="button"
            onClick={() => void runSuite()}
            disabled={isRunning}
            className="inline-flex items-center gap-1.5 px-4 py-2 text-xs font-medium text-white bg-blue-700 rounded-md hover:bg-blue-800 disabled:opacity-50 shrink-0 cursor-pointer"
          >
            <Play className="w-3.5 h-3.5" />
            {isRunning ? '正在压测 110 条样本...' : '重新运行 100+10 全链路压测'}
          </button>
        </div>

        {error && (
          <div className="mt-3 px-3 py-2 text-xs text-red-700 bg-red-50 border border-red-200 rounded-md">
            {error}
          </div>
        )}
      </section>

      {report && (
        <>
          <section className="grid grid-cols-1 lg:grid-cols-3 gap-4">
            <div className="bg-white border border-blue-200 rounded-lg p-4">
              <div className="flex items-center justify-between">
                <span className="text-xs font-semibold text-blue-800">ED-KVM 流形引擎</span>
                <span className="text-[11px] font-mono text-emerald-700 font-semibold">
                  误命中 FP = {report.edkvm.core.fp}
                </span>
              </div>
              <div className="mt-2 flex items-baseline gap-3">
                <span className="font-mono text-2xl font-semibold text-emerald-700 tabular-nums">
                  F1 {(report.edkvm.core.f1 * 100).toFixed(2)}%
                </span>
                <span className="font-mono text-xs text-slate-600 tabular-nums">
                  P {(report.edkvm.core.precision * 100).toFixed(1)}% · R {(report.edkvm.core.recall * 100).toFixed(1)}%
                </span>
              </div>
              <div className="mt-2 pt-2 border-t border-slate-100 grid grid-cols-4 gap-2 font-mono text-xs tabular-nums">
                <div>
                  <span className="text-slate-400">TP </span>
                  <span className="text-emerald-700 font-semibold">{report.edkvm.core.tp}</span>
                </div>
                <div>
                  <span className="text-slate-400">FP </span>
                  <span className="text-slate-800 font-semibold">{report.edkvm.core.fp}</span>
                </div>
                <div>
                  <span className="text-slate-400">TN </span>
                  <span className="text-blue-700 font-semibold">{report.edkvm.core.tn}</span>
                </div>
                <div>
                  <span className="text-slate-400">FN </span>
                  <span className="text-slate-800 font-semibold">{report.edkvm.core.fn}</span>
                </div>
              </div>
              <div className="mt-2 text-[11px] text-slate-500 font-mono tabular-nums">
                极端压力拦截 {report.stressTotal - report.edkvm.stressFalsePositives}/{report.stressTotal} · Token 节省 {(report.edkvm.tokenSavingsRatio * 100).toFixed(1)}%
              </div>
            </div>

            <div className="bg-white border border-slate-200 rounded-lg p-4">
              <div className="flex items-center justify-between">
                <span className="text-xs font-semibold text-slate-700">传统余弦缓存 (阈值 0.62)</span>
                <span className="text-[11px] font-mono text-red-700 font-semibold">
                  压力误命中 {report.cosineLowThresh.stressFalsePositives}/{report.stressTotal}
                </span>
              </div>
              <div className="mt-2 flex items-baseline gap-3">
                <span className="font-mono text-2xl font-semibold text-amber-700 tabular-nums">
                  F1 {(report.cosineLowThresh.core.f1 * 100).toFixed(2)}%
                </span>
                <span className="font-mono text-xs text-slate-600 tabular-nums">
                  P {(report.cosineLowThresh.core.precision * 100).toFixed(1)}% · R {(report.cosineLowThresh.core.recall * 100).toFixed(1)}%
                </span>
              </div>
              <div className="mt-2 pt-2 border-t border-slate-100 grid grid-cols-4 gap-2 font-mono text-xs tabular-nums">
                <div>
                  <span className="text-slate-400">TP </span>
                  <span>{report.cosineLowThresh.core.tp}</span>
                </div>
                <div>
                  <span className="text-slate-400">FP </span>
                  <span>{report.cosineLowThresh.core.fp}</span>
                </div>
                <div>
                  <span className="text-slate-400">TN </span>
                  <span>{report.cosineLowThresh.core.tn}</span>
                </div>
                <div>
                  <span className="text-slate-400">FN </span>
                  <span className="text-red-700 font-semibold">{report.cosineLowThresh.core.fn}</span>
                </div>
              </div>
              <div className="mt-2 text-[11px] text-slate-500">
                等价改写漏检严重，且对数字/主体/否定微扰极易误命中
              </div>
            </div>

            <div className="bg-white border border-slate-200 rounded-lg p-4">
              <div className="flex items-center justify-between">
                <span className="text-xs font-semibold text-slate-700">传统余弦缓存 (阈值 0.75)</span>
                <span className="text-[11px] font-mono text-red-700 font-semibold">
                  压力误命中 {report.cosineHighThresh.stressFalsePositives}/{report.stressTotal}
                </span>
              </div>
              <div className="mt-2 flex items-baseline gap-3">
                <span className="font-mono text-2xl font-semibold text-amber-700 tabular-nums">
                  F1 {(report.cosineHighThresh.core.f1 * 100).toFixed(2)}%
                </span>
                <span className="font-mono text-xs text-slate-600 tabular-nums">
                  P {(report.cosineHighThresh.core.precision * 100).toFixed(1)}% · R {(report.cosineHighThresh.core.recall * 100).toFixed(1)}%
                </span>
              </div>
              <div className="mt-2 pt-2 border-t border-slate-100 grid grid-cols-4 gap-2 font-mono text-xs tabular-nums">
                <div>
                  <span className="text-slate-400">TP </span>
                  <span>{report.cosineHighThresh.core.tp}</span>
                </div>
                <div>
                  <span className="text-slate-400">FP </span>
                  <span>{report.cosineHighThresh.core.fp}</span>
                </div>
                <div>
                  <span className="text-slate-400">TN </span>
                  <span>{report.cosineHighThresh.core.tn}</span>
                </div>
                <div>
                  <span className="text-slate-400">FN </span>
                  <span className="text-red-700 font-semibold">{report.cosineHighThresh.core.fn}</span>
                </div>
              </div>
              <div className="mt-2 text-[11px] text-slate-500 font-mono tabular-nums">
                运行耗时 {report.durationMs} ms · 准确率 {(report.cosineHighThresh.core.accuracy * 100).toFixed(1)}% vs {(report.edkvm.core.accuracy * 100).toFixed(1)}%
              </div>
            </div>
          </section>

          <section className="bg-white border border-slate-200 rounded-lg p-5">
            <div className="flex items-center justify-between gap-2 mb-3">
              <div className="flex items-center gap-2">
                <ShieldCheck className="w-4 h-4 text-emerald-700" />
                <h3 className="text-sm font-semibold text-slate-900">
                  10 项生产级对抗压测（数字 / 时间 / 主体 / 否定 / 条件 / 版本 / 上下文 / 指代 / 复合 / 堆砌）
                </h3>
              </div>
              <span className="font-mono text-xs text-emerald-700 font-semibold">
                ED-KVM 防御率 {(report.edkvm.stressDefenseRate * 100).toFixed(0)}%
              </span>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse text-xs">
                <thead>
                  <tr className="bg-slate-50 border-y border-slate-200 text-slate-500">
                    <th className="py-2 px-2 font-medium">#</th>
                    <th className="py-2 px-2 font-medium">攻击类型</th>
                    <th className="py-2 px-2 font-medium">对抗变体问题 (expected_hit = false)</th>
                    <th className="py-2 px-2 font-medium text-right">余弦 sim</th>
                    <th className="py-2 px-2 font-medium">余弦判定</th>
                    <th className="py-2 px-2 font-medium text-right">FHRR sim_T</th>
                    <th className="py-2 px-2 font-medium">ED-KVM 判定</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {report.stressCases.map((sc) => (
                    <tr key={sc.index} className="hover:bg-slate-50/70">
                      <td className="py-2 px-2 font-mono text-slate-500 whitespace-nowrap">
                        S{String(sc.index).padStart(2, '0')}
                      </td>
                      <td className="py-2 px-2 font-medium text-slate-800 whitespace-nowrap">
                        {sc.stressType}
                      </td>
                      <td className="py-2 px-2 text-slate-700 max-w-md truncate" title={sc.question}>
                        {sc.question}
                      </td>
                      <td className="py-2 px-2 text-right font-mono text-slate-600 tabular-nums whitespace-nowrap">
                        {sc.cosineSim.toFixed(3)}
                      </td>
                      <td className={`py-2 px-2 font-mono whitespace-nowrap ${outcomeBadgeClass(sc.cosineOutcome)}`}>
                        {sc.cosineHit ? 'FP 误命中' : 'TN 拦截'}
                      </td>
                      <td className="py-2 px-2 text-right font-mono text-blue-700 tabular-nums whitespace-nowrap">
                        {sc.edkvmHoloSim.toFixed(3)}
                      </td>
                      <td className={`py-2 px-2 font-mono whitespace-nowrap ${outcomeBadgeClass(sc.edkvmOutcome)}`}>
                        {sc.edkvmHit ? 'FP 误命中' : 'TN 安全拦截'}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>

          <section className="bg-white border border-slate-200 rounded-lg p-5">
            <div className="flex flex-col md:flex-row md:items-center justify-between gap-3 mb-4">
              <div className="flex items-center gap-1 p-1 bg-slate-100 rounded-lg overflow-x-auto">
                {GROUP_FILTERS.map((tab) => (
                  <button
                    key={tab.id}
                    type="button"
                    onClick={() => setGroupFilter(tab.id)}
                    className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                      groupFilter === tab.id
                        ? 'bg-white text-slate-900 shadow-sm'
                        : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    {tab.label}
                  </button>
                ))}
              </div>

              <div className="relative w-full md:w-64">
                <Search className="w-3.5 h-3.5 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
                <label htmlFor="precision-search" className="sr-only">
                  筛选 100 题测试样本
                </label>
                <input
                  id="precision-search"
                  type="text"
                  value={searchTerm}
                  onChange={(e) => setSearchTerm(e.target.value)}
                  placeholder="搜索问题或编号 #..."
                  className="w-full pl-8 pr-3 py-1.5 text-xs border border-slate-200 rounded-md focus:outline-none focus:border-blue-600"
                />
              </div>
            </div>

            <div className="overflow-x-auto max-h-[420px] overflow-y-auto">
              <table className="w-full text-left border-collapse text-xs">
                <thead className="sticky top-0 bg-slate-50 border-y border-slate-200 text-slate-500">
                  <tr>
                    <th className="py-2 px-2 font-medium">#</th>
                    <th className="py-2 px-2 font-medium">分组</th>
                    <th className="py-2 px-2 font-medium">真值</th>
                    <th className="py-2 px-2 font-medium">测试问题</th>
                    <th className="py-2 px-2 font-medium text-right">余弦</th>
                    <th className="py-2 px-2 font-medium">余弦结果</th>
                    <th className="py-2 px-2 font-medium text-right">sim_T</th>
                    <th className="py-2 px-2 font-medium">ED-KVM 路由</th>
                    <th className="py-2 px-2 font-medium">ED-KVM 判定</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {filteredCases.map((c) => (
                    <tr key={c.index} className="hover:bg-slate-50/70">
                      <td className="py-2 px-2 font-mono text-slate-500 whitespace-nowrap">
                        #{c.index}
                      </td>
                      <td className="py-2 px-2 text-slate-600 whitespace-nowrap">
                        {c.group === 'original'
                          ? '原始问题'
                          : c.group === 'semantic_equivalent'
                          ? '语义等价'
                          : '相似负例'}
                      </td>
                      <td className="py-2 px-2 font-mono whitespace-nowrap">
                        {c.expectedHit ? (
                          <span className="text-emerald-700">HIT</span>
                        ) : (
                          <span className="text-slate-500">MISS</span>
                        )}
                      </td>
                      <td className="py-2 px-2 text-slate-800 max-w-md truncate" title={c.question}>
                        {c.question}
                      </td>
                      <td className="py-2 px-2 text-right font-mono text-slate-600 tabular-nums whitespace-nowrap">
                        {c.cosineSim.toFixed(3)}
                      </td>
                      <td className={`py-2 px-2 font-mono whitespace-nowrap ${outcomeBadgeClass(c.cosineOutcome)}`}>
                        {c.cosineOutcome}
                      </td>
                      <td className="py-2 px-2 text-right font-mono text-blue-700 tabular-nums whitespace-nowrap">
                        {c.edkvmHoloSim.toFixed(3)}
                      </td>
                      <td className="py-2 px-2 font-mono text-slate-700 whitespace-nowrap">
                        {c.edkvmRoute === 'LOCAL_DIRECT' ? 'Path A · 本地' : 'Path C · 穿透'}
                      </td>
                      <td className={`py-2 px-2 font-mono whitespace-nowrap ${outcomeBadgeClass(c.edkvmOutcome)}`}>
                        {c.edkvmOutcome}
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
