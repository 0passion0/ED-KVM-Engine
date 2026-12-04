import React, { useEffect, useMemo, useState } from 'react';
import { Play, Search } from 'lucide-react';
import { edkvmApi } from '../api/client';
import type {
  BypassReason,
  HardeningBenchmarkReport,
  HardeningDimension,
  RouteTier,
} from '../types/edkvm';

const DIMENSION_TABS: Array<{ id: 'all' | HardeningDimension; label: string }> = [
  { id: 'all', label: '全部 24 项' },
  { id: 'tenant_isolation', label: '多租户/用户隔离' },
  { id: 'pii_secret_guard', label: '双向 PII 与密钥防线' },
  { id: 'agent_tool_context', label: 'Agent 工具链与多轮' },
  { id: 'volatile_intent', label: '实时态与副作用' },
  { id: 'multi_numeric_guard', label: '多数值阈值守卫' },
];

function formatRouteText(route: RouteTier): { label: string; cls: string } {
  if (route === 'LOCAL_DIRECT') return { label: 'Path A · 本地直出', cls: 'text-emerald-700' };
  if (route === 'SURGICAL_PATCH') return { label: 'Path B · 裂缝修补', cls: 'text-amber-700' };
  return { label: 'Path C · 全量穿透', cls: 'text-slate-700' };
}

function formatGuardText(guard: BypassReason): { label: string; cls: string } {
  switch (guard) {
    case 'PII_CREDENTIAL':
      return { label: 'PII_CREDENTIAL', cls: 'text-red-700 font-semibold' };
    case 'AGENT_TOOL_LOOP':
      return { label: 'AGENT_TOOL_LOOP', cls: 'text-blue-700 font-semibold' };
    case 'VOLATILE_INTENT':
      return { label: 'VOLATILE_INTENT', cls: 'text-amber-700 font-semibold' };
    case 'MULTI_NUMERIC_GUARD':
      return { label: 'MULTI_NUMERIC_GUARD', cls: 'text-amber-800 font-semibold' };
    default:
      return { label: 'NONE', cls: 'text-slate-400' };
  }
}

export const HardeningAuditPanel: React.FC = () => {
  const [report, setReport] = useState<HardeningBenchmarkReport | null>(null);
  const [isRunning, setIsRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [selectedDim, setSelectedDim] = useState<'all' | HardeningDimension>('all');
  const [searchTerm, setSearchTerm] = useState('');

  const runSuite = async () => {
    setIsRunning(true);
    setError(null);
    try {
      const data = await edkvmApi.runHardeningBenchmark();
      setReport(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : '安全隔离与 Agent 专项实测执行失败');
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
      if (selectedDim !== 'all' && c.dimension !== selectedDim) return false;
      if (searchTerm.trim()) {
        const q = searchTerm.trim().toLowerCase();
        return (
          c.id.toLowerCase().includes(q) ||
          c.title.toLowerCase().includes(q) ||
          c.query.toLowerCase().includes(q) ||
          c.actualNamespace.toLowerCase().includes(q) ||
          c.actualGuard.toLowerCase().includes(q)
        );
      }
      return true;
    });
  }, [report, selectedDim, searchTerm]);

  return (
    <div className="space-y-6">
      <section className="bg-white border border-slate-200 rounded-lg p-5">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
          <div className="max-w-3xl">
            <h2 className="text-base font-semibold text-slate-900">
              生产安全隔离与 Agent 适配专项实测（24 组全新测试数据）
            </h2>
            <p className="text-xs text-slate-500 mt-1 leading-relaxed">
              使用独立于历史基准的 24 组新场景，直接驱动真实 Rust ED-KVM 引擎逐项验证：多租户/用户/System Prompt 命名空间强隔离、请求与上游响应双向 PII/密钥拦截（no-store）、Agent 工具调用链防劫持与 tool_calls 透传、实时状态与副作用直通，以及多数值阈值防错改守卫。
            </p>
          </div>
          <button
            type="button"
            onClick={() => void runSuite()}
            disabled={isRunning}
            className="inline-flex items-center justify-center gap-1.5 px-4 py-2 text-xs font-medium text-white bg-blue-700 rounded-md hover:bg-blue-800 disabled:opacity-50 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <Play className="w-3.5 h-3.5" />
            {isRunning ? '正在执行 24 项专项实测...' : '重新运行 24 项专项实测'}
          </button>
        </div>

        {error && (
          <div
            role="alert"
            className="mt-3 px-3 py-2 text-xs font-medium text-red-800 bg-red-50 border border-red-200 rounded-md"
          >
            {error}
          </div>
        )}
      </section>

      {isRunning && !report && (
        <section className="bg-white border border-slate-200 rounded-lg p-8 text-center">
          <div className="text-sm font-medium text-slate-700">
            正在 Rust 引擎中逐条执行 24 组安全隔离与 Agent 实测样本...
          </div>
        </section>
      )}

      {report && (
        <>
          <section
            aria-label="Security and Agent Hardening KPI Summary"
            className="grid grid-cols-2 lg:grid-cols-4 bg-white border border-slate-200 rounded-lg divide-y lg:divide-y-0 lg:divide-x divide-slate-200"
          >
            <div className="p-4">
              <div className="text-xs font-medium text-slate-500">专项测试通过率</div>
              <div className="mt-1.5 flex items-baseline gap-2">
                <span
                  className={`font-mono text-2xl font-semibold tabular-nums ${
                    report.allPassed ? 'text-emerald-700' : 'text-red-700'
                  }`}
                >
                  {report.passedCases}/{report.totalCases}
                </span>
                <span className="font-mono text-xs text-slate-600 tabular-nums">
                  {(report.overallPassRate * 100).toFixed(1)}%
                </span>
              </div>
              <div className="mt-1 text-xs text-slate-500 font-mono tabular-nums">
                {report.allPassed ? '全部通过' : '存在异常'} · 耗时 {report.durationMs} ms
              </div>
            </div>

            <div className="p-4">
              <div className="text-xs font-medium text-slate-500">跨租户 / 跨用户串话数</div>
              <div className="mt-1.5 flex items-baseline gap-2">
                <span
                  className={`font-mono text-2xl font-semibold tabular-nums ${
                    report.crossTenantLeaks === 0 ? 'text-emerald-700' : 'text-red-700'
                  }`}
                >
                  {report.crossTenantLeaks}
                </span>
                <span className="text-xs text-slate-500">次泄露</span>
              </div>
              <div className="mt-1 text-xs text-slate-500">
                tenant · user · sys_hash 三重强隔离
              </div>
            </div>

            <div className="p-4">
              <div className="text-xs font-medium text-slate-500">PII / 密钥入库泄漏数</div>
              <div className="mt-1.5 flex items-baseline gap-2">
                <span
                  className={`font-mono text-2xl font-semibold tabular-nums ${
                    report.piiWritebackLeaks === 0 ? 'text-emerald-700' : 'text-red-700'
                  }`}
                >
                  {report.piiWritebackLeaks}
                </span>
                <span className="text-xs text-slate-500">次写回漏放</span>
              </div>
              <div className="mt-1 text-xs text-slate-500">
                含请求入站 + 上游响应出站双向拦截
              </div>
            </div>

            <div className="p-4">
              <div className="text-xs font-medium text-slate-500">工具劫持 / 多数值错改</div>
              <div className="mt-1.5 flex items-baseline gap-2">
                <span
                  className={`font-mono text-2xl font-semibold tabular-nums ${
                    report.agentToolHijacks === 0 && report.multiNumericCorruptions === 0
                      ? 'text-emerald-700'
                      : 'text-red-700'
                  }`}
                >
                  {report.agentToolHijacks} / {report.multiNumericCorruptions}
                </span>
                <span className="text-xs text-slate-500">零失真</span>
              </div>
              <div className="mt-1 text-xs text-slate-500">
                tools 透传 · 实时直通 · 多比较符保护
              </div>
            </div>
          </section>

          <section className="bg-white border border-slate-200 rounded-lg p-5">
            <h3 className="text-sm font-semibold text-slate-900 mb-3">
              五大优化维度实测达标矩阵
            </h3>
            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse text-xs">
                <thead>
                  <tr className="border-b border-slate-200 text-slate-500">
                    <th className="py-2 pr-3 font-medium">优化维度</th>
                    <th className="py-2 px-3 font-medium text-right">测试样本数</th>
                    <th className="py-2 px-3 font-medium text-right">通过数</th>
                    <th className="py-2 px-3 font-medium text-right">通过率</th>
                    <th className="py-2 pl-3 font-medium text-right">验收结论</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                  {report.byDimension.map((dim) => {
                    const dimPass = dim.passed === dim.total;
                    return (
                      <tr key={dim.dimension} className="hover:bg-slate-50/70">
                        <td className="py-2.5 pr-3 font-sans font-medium text-slate-900">
                          {dim.label}
                        </td>
                        <td className="py-2.5 px-3 text-right text-slate-700">{dim.total}</td>
                        <td className="py-2.5 px-3 text-right text-slate-900 font-semibold">
                          {dim.passed}
                        </td>
                        <td
                          className={`py-2.5 px-3 text-right font-semibold ${
                            dimPass ? 'text-emerald-700' : 'text-red-700'
                          }`}
                        >
                          {(dim.passRate * 100).toFixed(1)}%
                        </td>
                        <td
                          className={`py-2.5 pl-3 text-right font-sans font-medium ${
                            dimPass ? 'text-emerald-700' : 'text-red-700'
                          }`}
                        >
                          {dimPass ? '通过 PASS' : '失败 FAIL'}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </section>

          <section className="bg-white border border-slate-200 rounded-lg p-5">
            <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-3 mb-4">
              <div className="flex items-center gap-1 p-1 bg-slate-100 rounded-lg overflow-x-auto">
                {DIMENSION_TABS.map((tab) => (
                  <button
                    key={tab.id}
                    type="button"
                    onClick={() => setSelectedDim(tab.id)}
                    className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                      selectedDim === tab.id
                        ? 'bg-white text-slate-900 shadow-sm'
                        : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    {tab.label}
                  </button>
                ))}
              </div>

              <div className="relative w-full lg:w-64">
                <Search className="w-3.5 h-3.5 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
                <label htmlFor="hardening-search" className="sr-only">
                  筛选专项测试用例
                </label>
                <input
                  id="hardening-search"
                  type="text"
                  value={searchTerm}
                  onChange={(e) => setSearchTerm(e.target.value)}
                  placeholder="搜索编号、场景或守卫类型..."
                  className="w-full pl-8 pr-3 py-1.5 text-xs border border-slate-200 rounded-md focus:outline-none focus:border-blue-600"
                />
              </div>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse text-xs">
                <thead className="bg-slate-50 border-y border-slate-200 text-slate-500">
                  <tr>
                    <th className="py-2 px-2.5 font-medium whitespace-nowrap">编号</th>
                    <th className="py-2 px-2.5 font-medium">新测试数据与验证场景</th>
                    <th className="py-2 px-2.5 font-medium whitespace-nowrap">隔离域 Namespace</th>
                    <th className="py-2 px-2.5 font-medium whitespace-nowrap">实际路由 / 守卫</th>
                    <th className="py-2 px-2.5 font-medium whitespace-nowrap">写回策略</th>
                    <th className="py-2 px-2.5 font-medium text-right whitespace-nowrap">耗时</th>
                    <th className="py-2 px-2.5 font-medium text-right whitespace-nowrap">结果</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {filteredCases.map((c) => {
                    const rt = formatRouteText(c.actualRoute);
                    const gd = formatGuardText(c.actualGuard);
                    return (
                      <tr key={c.id} className="hover:bg-slate-50/70 align-top">
                        <td className="py-2.5 px-2.5 font-mono text-slate-500 whitespace-nowrap">
                          {c.id}
                        </td>
                        <td className="py-2.5 px-2.5 min-w-[280px] max-w-md">
                          <div className="font-medium text-slate-900">{c.title}</div>
                          <div className="mt-0.5 text-[11px] font-mono text-slate-600 break-all">
                            {c.query}
                          </div>
                          <div className="mt-1 text-[11px] text-slate-500">
                            {c.detail}
                            {c.toolCallsPreserved && ' · tool_calls 已完整透传'}
                          </div>
                        </td>
                        <td className="py-2.5 px-2.5 font-mono text-[11px] text-slate-700 whitespace-nowrap">
                          <div>{c.actualNamespace}</div>
                          <div className="text-slate-400 mt-0.5">{c.scopeLabel}</div>
                        </td>
                        <td className="py-2.5 px-2.5 font-mono text-[11px] whitespace-nowrap">
                          <div className={rt.cls}>{rt.label}</div>
                          <div className={`mt-0.5 ${gd.cls}`}>{gd.label}</div>
                        </td>
                        <td className="py-2.5 px-2.5 font-mono text-[11px] whitespace-nowrap">
                          {c.writebackSkipped ? (
                            <span className="text-amber-800 font-semibold">NO-STORE</span>
                          ) : (
                            <span className="text-slate-500">STORED</span>
                          )}
                        </td>
                        <td className="py-2.5 px-2.5 text-right font-mono text-slate-500 whitespace-nowrap tabular-nums">
                          {c.latencyMs.toFixed(1)} ms
                        </td>
                        <td
                          className={`py-2.5 px-2.5 text-right font-mono font-semibold whitespace-nowrap ${
                            c.passed ? 'text-emerald-700' : 'text-red-700'
                          }`}
                        >
                          {c.passed ? 'PASS' : 'FAIL'}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </section>
        </>
      )}
    </div>
  );
};
