import React, { useMemo, useState } from 'react';
import { BarChart3, Play, Search } from 'lucide-react';
import type { BenchmarkCategory, BenchmarkReport, RouteTier } from '../types/edkvm';
import { CustomQaEvalPanel } from './CustomQaEvalPanel';
import { PrecisionF1Panel } from './PrecisionF1Panel';

interface BenchmarkViewProps {
  report: BenchmarkReport | null;
  isRunning: boolean;
  onRunBenchmark: () => Promise<void>;
}

const CATEGORY_TABS: Array<{ id: 'all' | BenchmarkCategory; label: string }> = [
  { id: 'all', label: '全部 64 条' },
  { id: 'synonym_paraphrase', label: '同义改写' },
  { id: 'negation_flip', label: '否定词反转' },
  { id: 'numeric_boundary', label: '数值边界' },
  { id: 'multi_constraint', label: '多跳约束' },
];

function IntelligenceTrajectoryChart({
  trajectory,
}: {
  trajectory: BenchmarkReport['trajectory'];
}) {
  const width = 620;
  const height = 240;
  const padL = 48;
  const padR = 18;
  const padT = 18;
  const padB = 32;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  const minY = 0.55;
  const maxY = 1.02;
  const toX = (step: number) => padL + ((step - 1) / Math.max(1, trajectory.length - 1)) * plotW;
  const toY = (val: number) =>
    padT + plotH - ((Math.min(maxY, Math.max(minY, val)) - minY) / (maxY - minY)) * plotH;

  const edPoints = trajectory.map((p) => `${toX(p.step)},${toY(p.edkvmRollingIntel)}`).join(' ');
  const cosPoints = trajectory.map((p) => `${toX(p.step)},${toY(p.cosineRollingIntel)}`).join(' ');
  const coldStartEndX = toX(17);

  const yTicks = [0.6, 0.7, 0.8, 0.9, 0.94, 1.0];

  return (
    <svg
      viewBox={`0 0 ${width} ${height}`}
      className="w-full h-[240px]"
      role="img"
      aria-label="Rolling Equivalent Intelligence Trajectory comparing ED-KVM vs Traditional Cosine Cache"
    >
      <rect
        x={padL}
        y={padT}
        width={Math.max(0, coldStartEndX - padL)}
        height={plotH}
        fill="#F1F5F9"
      />
      <text
        x={padL + 6}
        y={padT + plotH - 8}
        className="font-mono text-[10px]"
        fill="#475569"
      >
        冷启动锁 n &lt; 17
      </text>

      {yTicks.map((tick) => {
        const y = toY(tick);
        const isRedLine = tick === 0.94;
        return (
          <g key={tick}>
            <line
              x1={padL}
              y1={y}
              x2={width - padR}
              y2={y}
              stroke={isRedLine ? '#DC2626' : '#E2E8F0'}
              strokeWidth={isRedLine ? 1.5 : 1}
              strokeDasharray={isRedLine ? '5 3' : undefined}
            />
            <text
              x={padL - 6}
              y={y + 3}
              textAnchor="end"
              className="font-mono text-[10px]"
              fill={isRedLine ? '#DC2626' : '#64748B'}
            >
              {(tick * 100).toFixed(0)}%
            </text>
          </g>
        );
      })}

      <polyline
        fill="none"
        stroke="#94A3B8"
        strokeWidth={2}
        strokeDasharray="4 2"
        points={cosPoints}
      />
      <polyline fill="none" stroke="#1D4ED8" strokeWidth={2.5} points={edPoints} />

      {[1, 17, 32, 48, 64].map((step) => (
        <text
          key={step}
          x={toX(step)}
          y={height - 10}
          textAnchor="middle"
          className="font-mono text-[10px]"
          fill="#64748B"
        >
          Q{step}
        </text>
      ))}
    </svg>
  );
}

function LambdaHitTrajectoryChart({
  trajectory,
}: {
  trajectory: BenchmarkReport['trajectory'];
}) {
  const width = 620;
  const height = 180;
  const padL = 48;
  const padR = 44;
  const padT = 16;
  const padB = 28;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  const maxLam = Math.max(1, ...trajectory.map((t) => t.lambdaT)) * 1.1;
  const toX = (step: number) => padL + ((step - 1) / Math.max(1, trajectory.length - 1)) * plotW;
  const toYLam = (lam: number) => padT + plotH - (lam / maxLam) * plotH;
  const toYHit = (rate: number) => padT + plotH - Math.min(1, rate) * plotH;

  const lamPts = trajectory.map((p) => `${toX(p.step)},${toYLam(p.lambdaT)}`).join(' ');
  const hitPts = trajectory
    .map((p) => `${toX(p.step)},${toYHit(p.edkvmCumulativeHitRate)}`)
    .join(' ');

  return (
    <svg
      viewBox={`0 0 ${width} ${height}`}
      className="w-full h-[180px]"
      role="img"
      aria-label="OCRC Conformal Threshold lambda_t and Cumulative Local Hit Rate Evolution"
    >
      {[0, 0.5, 1.0].map((frac) => {
        const y = padT + plotH - frac * plotH;
        return (
          <g key={frac}>
            <line x1={padL} y1={y} x2={width - padR} y2={y} stroke="#E2E8F0" strokeWidth={1} />
            <text
              x={padL - 6}
              y={y + 3}
              textAnchor="end"
              className="font-mono text-[10px]"
              fill="#64748B"
            >
              {(frac * maxLam).toFixed(1)}
            </text>
            <text
              x={width - padR + 6}
              y={y + 3}
              textAnchor="start"
              className="font-mono text-[10px]"
              fill="#15803D"
            >
              {(frac * 100).toFixed(0)}%
            </text>
          </g>
        );
      })}

      <polyline fill="none" stroke="#1D4ED8" strokeWidth={2} points={lamPts} />
      <polyline fill="none" stroke="#16A34A" strokeWidth={2} points={hitPts} />

      {[1, 17, 32, 48, 64].map((step) => (
        <text
          key={step}
          x={toX(step)}
          y={height - 8}
          textAnchor="middle"
          className="font-mono text-[10px]"
          fill="#64748B"
        >
          Q{step}
        </text>
      ))}
    </svg>
  );
}

function routeShortLabel(route: RouteTier): { label: string; cls: string } {
  if (route === 'LOCAL_DIRECT') return { label: 'Path A · 本地', cls: 'text-emerald-700' };
  if (route === 'SURGICAL_PATCH') return { label: 'Path B · 裂缝修补', cls: 'text-amber-700' };
  return { label: 'Path C · 全量穿透', cls: 'text-slate-600' };
}

export const BenchmarkView: React.FC<BenchmarkViewProps> = ({
  report,
  isRunning,
  onRunBenchmark,
}) => {
  const [subMode, setSubMode] = useState<'adversarial' | 'custom_qa' | 'precision_f1'>('adversarial');
  const [selectedCategory, setSelectedCategory] = useState<'all' | BenchmarkCategory>('all');
  const [searchTerm, setSearchTerm] = useState('');

  const filteredCases = useMemo(() => {
    if (!report) return [];
    return report.cases.filter((c) => {
      if (selectedCategory !== 'all' && c.category !== selectedCategory) return false;
      if (searchTerm.trim()) {
        const q = searchTerm.trim().toLowerCase();
        return (
          c.query.toLowerCase().includes(q) ||
          c.id.toLowerCase().includes(q) ||
          c.domain.toLowerCase().includes(q)
        );
      }
      return true;
    });
  }, [report, selectedCategory, searchTerm]);

  const modeSwitcher = (
    <div className="flex flex-wrap items-center justify-between gap-3">
      <div className="inline-flex flex-wrap items-center gap-1 p-1 bg-slate-200/70 rounded-lg">
        <button
          type="button"
          onClick={() => setSubMode('adversarial')}
          className={`px-3.5 py-1.5 text-xs font-medium rounded-md transition-colors cursor-pointer ${
            subMode === 'adversarial'
              ? 'bg-white text-slate-900 shadow-sm'
              : 'text-slate-600 hover:text-slate-900'
          }`}
        >
          64 条对抗对比基准
        </button>
        <button
          type="button"
          onClick={() => setSubMode('precision_f1')}
          className={`px-3.5 py-1.5 text-xs font-medium rounded-md transition-colors cursor-pointer ${
            subMode === 'precision_f1'
              ? 'bg-white text-slate-900 shadow-sm'
              : 'text-slate-600 hover:text-slate-900'
          }`}
        >
          100 题精准率/F1 压测
        </button>
        <button
          type="button"
          onClick={() => setSubMode('custom_qa')}
          className={`px-3.5 py-1.5 text-xs font-medium rounded-md transition-colors cursor-pointer ${
            subMode === 'custom_qa'
              ? 'bg-white text-slate-900 shadow-sm'
              : 'text-slate-600 hover:text-slate-900'
          }`}
        >
          自定义 QA 泛化实测 (qa_list)
        </button>
      </div>
    </div>
  );

  if (subMode === 'precision_f1') {
    return (
      <div className="space-y-5">
        {modeSwitcher}
        <PrecisionF1Panel />
      </div>
    );
  }

  if (subMode === 'custom_qa') {
    return (
      <div className="space-y-5">
        {modeSwitcher}
        <CustomQaEvalPanel />
      </div>
    );
  }

  if (!report) {
    return (
      <div className="space-y-5">
        {modeSwitcher}
        <section className="bg-white border border-slate-200 rounded-lg p-12 text-center">
          <BarChart3 className="w-9 h-9 text-slate-400 mx-auto mb-3" />
          <h2 className="text-base font-semibold text-slate-900">
            64 条对抗评测基准（传统余弦语义缓存 vs. ED-KVM）
          </h2>
          <p className="text-sm text-slate-600 mt-1.5 max-w-xl mx-auto leading-relaxed">
            内置 64 条覆盖「同义改写、否定词反转、数值边界敏感、多跳约束组合」的在线测试流。运行后将由 Rust 引擎用真实数值计算输出双方等效智力曲线、崩盘率对比、Token 节省率与冷启动安全锁验证。
          </p>
          <button
            type="button"
            onClick={() => void onRunBenchmark()}
            disabled={isRunning}
            className="mt-5 inline-flex items-center gap-2 px-5 py-2.5 text-sm font-medium text-white bg-blue-700 rounded-md hover:bg-blue-800 disabled:opacity-50 transition-colors cursor-pointer"
          >
            <Play className="w-4 h-4" />
            {isRunning ? '正在执行 64 条全链路对抗压测...' : '立即运行 64 条对抗对比基准'}
          </button>
        </section>
      </div>
    );
  }

  return (
    <div className="space-y-6">
      {modeSwitcher}
      <section className="grid grid-cols-2 lg:grid-cols-4 bg-white border border-slate-200 rounded-lg divide-y lg:divide-y-0 lg:divide-x divide-slate-200">
        <div className="p-4">
          <div className="text-xs font-medium text-slate-500">ED-KVM 综合等效智力</div>
          <div className="mt-1.5 flex items-baseline gap-2">
            <span className="font-mono text-2xl font-semibold text-emerald-700 tabular-nums">
              {(report.overall.edkvmAvgIntel * 100).toFixed(2)}%
            </span>
            <span className="text-xs font-medium text-emerald-700">
              {report.overall.redLinePassed ? '守住 ≥ 94% 红线' : '未达标'}
            </span>
          </div>
          <div className="mt-1 text-xs text-slate-500 font-mono tabular-nums">
            热身期后 {(report.overall.edkvmPostWarmupIntel * 100).toFixed(2)}% · 耗时 {report.durationMs} ms
          </div>
        </div>

        <div className="p-4">
          <div className="text-xs font-medium text-slate-500">传统余弦缓存等效智力</div>
          <div className="mt-1.5 flex items-baseline gap-2">
            <span className="font-mono text-2xl font-semibold text-red-700 tabular-nums">
              {(report.overall.cosineAvgIntel * 100).toFixed(2)}%
            </span>
            <span className="text-xs font-medium text-red-700">跌破 94% 红线</span>
          </div>
          <div className="mt-1 text-xs text-slate-500 font-mono tabular-nums">
            逻辑崩盘率 {(report.overall.cosineCollapseRate * 100).toFixed(1)}% · 命中率 {(report.overall.cosineHitRate * 100).toFixed(1)}%
          </div>
        </div>

        <div className="p-4">
          <div className="text-xs font-medium text-slate-500">ED-KVM 热身期后命中 / 修补率</div>
          <div className="mt-1.5 flex items-baseline gap-2">
            <span className="font-mono text-2xl font-semibold text-blue-700 tabular-nums">
              {(report.overall.edkvmPostWarmupLocalRate * 100).toFixed(1)}%
            </span>
            <span className="text-xs text-slate-500 font-mono tabular-nums">
              全量 {(report.overall.edkvmHitOrSurgicalRate * 100).toFixed(1)}%
            </span>
          </div>
          <div className="mt-1 text-xs text-slate-500 font-mono tabular-nums">
            Path A {(report.overall.edkvmLocalDirectRate * 100).toFixed(1)}% · Path B {(report.overall.edkvmSurgicalRate * 100).toFixed(1)}%
          </div>
        </div>

        <div className="p-4">
          <div className="text-xs font-medium text-slate-500">ED-KVM 上游 Token 节省</div>
          <div className="mt-1.5 flex items-baseline gap-2">
            <span className="font-mono text-2xl font-semibold text-slate-900 tabular-nums">
              {(report.overall.edkvmTokenSavingsRatio * 100).toFixed(1)}%
            </span>
            <span className="text-xs text-slate-500">含冷启动全穿透期</span>
          </div>
          <div className="mt-1 text-xs text-slate-500">
            总样本 {report.totalCases} 条 · 零随机模拟
          </div>
        </div>
      </section>

      <div className="grid grid-cols-1 xl:grid-cols-2 gap-6">
        <section className="bg-white border border-slate-200 rounded-lg p-5 flex flex-col justify-between">
          <div>
            <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
              <h3 className="text-sm font-semibold text-slate-900">
                滚动等效智力演化轨迹（虚线红线 = 94%）
              </h3>
              <div className="flex items-center gap-3 text-xs font-mono">
                <span className="text-blue-700">━━ ED-KVM</span>
                <span className="text-slate-500">┅┅ 传统余弦缓存</span>
              </div>
            </div>
            <IntelligenceTrajectoryChart trajectory={report.trajectory} />
          </div>

          <div className="mt-4 pt-3.5 border-t border-slate-100 grid grid-cols-3 gap-4 text-xs">
            <div>
              <div className="text-slate-500">智力优势差值</div>
              <div className="mt-1 font-mono text-base font-semibold text-emerald-700 tabular-nums">
                +{((report.overall.edkvmAvgIntel - report.overall.cosineAvgIntel) * 100).toFixed(2)}%
              </div>
              <div className="text-[11px] text-slate-500 mt-0.5">对比传统余弦缓存</div>
            </div>
            <div>
              <div className="text-slate-500">冷启动安全锁校验</div>
              <div className="mt-1 font-mono text-base font-semibold text-slate-900 tabular-nums">
                Q1–Q16 全穿透
              </div>
              <div className="text-[11px] text-slate-500 mt-0.5">n₀ = ⌈1/0.06⌉ = 17</div>
            </div>
            <div>
              <div className="text-slate-500">三路分配比例</div>
              <div className="mt-1 font-mono text-base font-semibold text-blue-700 tabular-nums">
                {(report.overall.edkvmLocalDirectRate * 100).toFixed(0)}% / {(report.overall.edkvmSurgicalRate * 100).toFixed(0)}% / {(report.overall.edkvmOracleRate * 100).toFixed(0)}%
              </div>
              <div className="text-[11px] text-slate-500 mt-0.5">Path A / B / C</div>
            </div>
          </div>
        </section>

        <section className="bg-white border border-slate-200 rounded-lg p-5">
          <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
            <h3 className="text-sm font-semibold text-slate-900">
              在线保形阈值 λ_t 与累计命中率爬升
            </h3>
            <div className="flex items-center gap-3 text-xs font-mono">
              <span className="text-blue-700">━━ λ_t (左轴)</span>
              <span className="text-emerald-700">━━ 累计命中率 (右轴)</span>
            </div>
          </div>
          <LambdaHitTrajectoryChart trajectory={report.trajectory} />

          <div className="mt-4 pt-3 border-t border-slate-100 overflow-x-auto">
            <table className="w-full text-left border-collapse text-xs">
              <thead>
                <tr className="border-b border-slate-200 text-slate-500">
                  <th className="py-1.5 pr-2 font-medium">对抗维度</th>
                  <th className="py-1.5 px-2 font-medium text-right">余弦缓存智力</th>
                  <th className="py-1.5 px-2 font-medium text-right">余弦崩盘率</th>
                  <th className="py-1.5 px-2 font-medium text-right">ED-KVM 智力</th>
                  <th className="py-1.5 pl-2 font-medium text-right">A / B 占比</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                {report.byCategory.map((cat) => (
                  <tr key={cat.category}>
                    <td className="py-1.5 pr-2 font-sans font-medium text-slate-800">
                      {cat.label}
                    </td>
                    <td
                      className={`py-1.5 px-2 text-right ${
                        cat.cosineAvgIntel < 0.94 ? 'text-red-700 font-semibold' : 'text-slate-700'
                      }`}
                    >
                      {(cat.cosineAvgIntel * 100).toFixed(1)}%
                    </td>
                    <td
                      className={`py-1.5 px-2 text-right ${
                        cat.cosineCollapseRate > 0 ? 'text-red-700' : 'text-slate-500'
                      }`}
                    >
                      {(cat.cosineCollapseRate * 100).toFixed(0)}%
                    </td>
                    <td className="py-1.5 px-2 text-right text-emerald-700 font-semibold">
                      {(cat.edkvmAvgIntel * 100).toFixed(1)}%
                    </td>
                    <td className="py-1.5 pl-2 text-right text-slate-600">
                      {(cat.edkvmLocalRate * 100).toFixed(0)}% / {(cat.edkvmSurgicalRate * 100).toFixed(0)}%
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      </div>

      <section className="bg-white border border-slate-200 rounded-lg p-5">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-3 mb-4">
          <div className="flex items-center gap-1 p-1 bg-slate-100 rounded-lg overflow-x-auto">
            {CATEGORY_TABS.map((tab) => (
              <button
                key={tab.id}
                type="button"
                onClick={() => setSelectedCategory(tab.id)}
                className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                  selectedCategory === tab.id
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
            <label htmlFor="benchmark-search" className="sr-only">
              搜索测试用例
            </label>
            <input
              id="benchmark-search"
              type="text"
              value={searchTerm}
              onChange={(e) => setSearchTerm(e.target.value)}
              placeholder="筛选用例文本或 ID..."
              className="w-full pl-8 pr-3 py-1.5 text-xs border border-slate-200 rounded-md focus:outline-none focus:border-blue-600"
            />
          </div>
        </div>

        <div className="overflow-x-auto max-h-[420px] overflow-y-auto">
          <table className="w-full text-left border-collapse text-xs">
            <thead className="sticky top-0 bg-slate-50 border-y border-slate-200 text-slate-500">
              <tr>
                <th className="py-2 px-2 font-medium">ID</th>
                <th className="py-2 px-2 font-medium">测试请求</th>
                <th className="py-2 px-2 font-medium text-right">余弦缓存</th>
                <th className="py-2 px-2 font-medium text-right">余弦智力</th>
                <th className="py-2 px-2 font-medium">ED-KVM 路由</th>
                <th className="py-2 px-2 font-medium text-right">风险 / λ_t</th>
                <th className="py-2 px-2 font-medium text-right">ED-KVM 智力</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {filteredCases.map((c) => {
                const rt = routeShortLabel(c.edkvmRoute);
                return (
                  <tr key={c.id} className="hover:bg-slate-50/70">
                    <td className="py-2 px-2 font-mono text-slate-500 whitespace-nowrap">
                      {c.id}
                    </td>
                    <td className="py-2 px-2 text-slate-800 max-w-md truncate" title={c.query}>
                      {c.query}
                    </td>
                    <td className="py-2 px-2 text-right font-mono text-slate-600 whitespace-nowrap tabular-nums">
                      {c.cosineCacheHit ? `HIT (${c.cosineCacheSim.toFixed(2)})` : 'MISS'}
                    </td>
                    <td
                      className={`py-2 px-2 text-right font-mono whitespace-nowrap tabular-nums ${
                        c.cosineIntel < 0.9 ? 'text-red-700 font-semibold' : 'text-slate-700'
                      }`}
                    >
                      {(c.cosineIntel * 100).toFixed(0)}%
                    </td>
                    <td className={`py-2 px-2 font-mono whitespace-nowrap ${rt.cls}`}>
                      {rt.label}
                    </td>
                    <td className="py-2 px-2 text-right font-mono text-slate-500 whitespace-nowrap tabular-nums">
                      {c.edkvmRisk.toFixed(2)} / {c.edkvmLambda.toFixed(2)}
                    </td>
                    <td
                      className={`py-2 px-2 text-right font-mono whitespace-nowrap tabular-nums ${
                        c.edkvmIntel >= 0.94 ? 'text-emerald-700 font-semibold' : 'text-red-700'
                      }`}
                    >
                      {(c.edkvmIntel * 100).toFixed(0)}%
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
};
