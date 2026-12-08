import { useMemo, useState } from 'react';
import type { EChartsOption } from 'echarts';
import { motion } from 'framer-motion';
import {
  Activity,
  Cpu,
  Database,
  Flame,
  GitBranch,
  Layers,
  ShieldAlert,
  Sparkles,
  TrendingUp,
  Zap,
} from 'lucide-react';
import type { OverviewResponse } from '../types';
import { formatCompactNumber, formatDurationMs, formatTimeShort, formatUsd } from '../lib/format';
import { EChart } from './EChart';

interface OverviewCockpitProps {
  overview: OverviewResponse;
  isDark: boolean;
  onInitDb: () => Promise<void>;
  onCreateDemoDb: () => Promise<void>;
  busyAction: string | null;
}

const MODEL_COLORS = ['#10b981', '#06b6d4', '#8b5cf6', '#f59e0b', '#ec4899', '#3b82f6'];

export function OverviewCockpit({
  overview,
  isDark,
  onInitDb,
  onCreateDemoDb,
  busyAction,
}: OverviewCockpitProps) {
  const [rankTab, setRankTab] = useState<'account' | 'model' | 'tenant'>('account');

  const { summary, timeline, radialSlices, models, accounts, tenants, routeBreakdown, scatterPoints, meta } =
    overview;

  const textMuted = isDark ? '#94a3b8' : '#64748b';
  const gridLine = isDark ? 'rgba(148,163,184,0.12)' : 'rgba(15,23,42,0.08)';
  const tooltipBg = isDark ? 'rgba(10, 16, 32, 0.94)' : 'rgba(255, 255, 255, 0.96)';
  const tooltipText = isDark ? '#e2e8f0' : '#0f172a';

  const radialOption = useMemo<EChartsOption>(() => {
    const data = radialSlices.map((s) => {
      const ratio = s.hitRatio;
      const color =
        s.requests === 0
          ? isDark
            ? 'rgba(148,163,184,0.14)'
            : 'rgba(100,116,139,0.14)'
          : ratio >= 0.7
            ? '#10b981'
            : ratio >= 0.4
              ? '#06b6d4'
              : '#818cf8';
      return {
        value: s.requests === 0 ? 1 : Math.max(2, s.totalTokens || s.requests * 100),
        sliceData: s,
        itemStyle: {
          color,
          borderRadius: 6,
          shadowBlur: s.requests > 0 ? 10 : 0,
          shadowColor: s.requests > 0 ? 'rgba(16,185,129,0.35)' : 'transparent',
        },
      };
    });

    return {
      tooltip: {
        trigger: 'item',
        backgroundColor: tooltipBg,
        borderColor: 'rgba(34,211,238,0.28)',
        textStyle: { color: tooltipText, fontSize: 12 },
        formatter: (params: unknown) => {
          const item = params as { data?: { sliceData?: (typeof radialSlices)[number] } };
          const sd = item?.data?.sliceData;
          if (!sd) return '';
          return [
            `<div style="font-weight:600;margin-bottom:4px">时间分片 #${sd.slice + 1}</div>`,
            `请求数: <b>${sd.requests}</b>`,
            `总 Tokens: <b>${formatCompactNumber(sd.totalTokens)}</b>`,
            `缓存节省: <b style="color:#10b981">${formatCompactNumber(sd.savedTokens)}</b>`,
            `命中率: <b>${(sd.hitRatio * 100).toFixed(1)}%</b>`,
          ].join('<br/>');
        },
      },
      polar: { radius: ['46%', '94%'] },
      angleAxis: {
        type: 'category',
        data: radialSlices.map((s) => String(s.slice + 1)),
        show: false,
      },
      radiusAxis: { show: false, type: 'value' },
      series: [
        {
          type: 'bar',
          coordinateSystem: 'polar',
          barWidth: 4,
          data,
          animationDuration: 650,
        },
      ],
    };
  }, [radialSlices, isDark, tooltipBg, tooltipText]);

  const timelineOption = useMemo<EChartsOption>(() => {
    const labels = timeline.map((t) => formatTimeShort(t.bucketMs));
    return {
      tooltip: {
        trigger: 'axis',
        backgroundColor: tooltipBg,
        borderColor: 'rgba(34,211,238,0.28)',
        textStyle: { color: tooltipText, fontSize: 12 },
        axisPointer: { type: 'shadow' },
      },
      legend: {
        top: 0,
        right: 0,
        textStyle: { color: textMuted, fontSize: 11 },
        itemWidth: 10,
        itemHeight: 10,
      },
      grid: { left: 42, right: 48, top: 34, bottom: 26 },
      xAxis: {
        type: 'category',
        data: labels,
        axisLine: { lineStyle: { color: gridLine } },
        axisLabel: { color: textMuted, fontSize: 11 },
      },
      yAxis: [
        {
          type: 'value',
          name: '请求数',
          nameTextStyle: { color: textMuted, fontSize: 11 },
          splitLine: { lineStyle: { color: gridLine } },
          axisLabel: { color: textMuted, fontSize: 11 },
        },
        {
          type: 'value',
          name: '延迟 ms',
          nameTextStyle: { color: textMuted, fontSize: 11 },
          splitLine: { show: false },
          axisLabel: { color: textMuted, fontSize: 11 },
        },
      ],
      series: [
        {
          name: 'LOCAL_DIRECT',
          type: 'bar',
          stack: 'reqs',
          barMaxWidth: 18,
          itemStyle: { color: '#10b981', borderRadius: [0, 0, 0, 0] },
          data: timeline.map((t) => t.directHits),
        },
        {
          name: 'SURGICAL_PATCH',
          type: 'bar',
          stack: 'reqs',
          barMaxWidth: 18,
          itemStyle: { color: '#06b6d4' },
          data: timeline.map((t) => t.partialHits),
        },
        {
          name: 'FULL_ORACLE',
          type: 'bar',
          stack: 'reqs',
          barMaxWidth: 18,
          itemStyle: { color: '#818cf8' },
          data: timeline.map((t) => t.oracleMisses),
        },
        {
          name: 'ERROR',
          type: 'bar',
          stack: 'reqs',
          barMaxWidth: 18,
          itemStyle: { color: '#f43f5e', borderRadius: [4, 4, 0, 0] },
          data: timeline.map((t) => t.errors),
        },
        {
          name: '平均延迟',
          type: 'line',
          yAxisIndex: 1,
          smooth: true,
          symbol: 'circle',
          symbolSize: 5,
          lineStyle: { width: 2, color: '#f59e0b', type: 'dashed' },
          itemStyle: { color: '#f59e0b' },
          data: timeline.map((t) => Number(t.avgLatencyMs.toFixed(1))),
        },
      ],
    };
  }, [timeline, textMuted, gridLine, tooltipBg, tooltipText]);

  const scatterOption = useMemo<EChartsOption>(() => {
    const routePalette: Record<string, string> = {
      LOCAL_DIRECT: '#10b981',
      SURGICAL_PATCH: '#06b6d4',
      FULL_ORACLE: '#818cf8',
      ERROR: '#f43f5e',
    };
    const groups = ['LOCAL_DIRECT', 'SURGICAL_PATCH', 'FULL_ORACLE', 'ERROR'];
    return {
      tooltip: {
        trigger: 'item',
        backgroundColor: tooltipBg,
        borderColor: 'rgba(34,211,238,0.28)',
        textStyle: { color: tooltipText, fontSize: 12 },
        formatter: (params: unknown) => {
          const p = params as { data?: { raw?: (typeof scatterPoints)[number] } };
          const r = p?.data?.raw;
          if (!r) return '';
          return [
            `<div style="font-weight:600;margin-bottom:4px">#${r.id} · ${r.route}</div>`,
            `模型: <b>${r.model}</b>`,
            `阶段: <b>${r.decisionStage}</b>`,
            `相似度: <b>${r.similarityScore.toFixed(3)}</b> · 风险: <b>${r.riskScore.toFixed(3)}</b>`,
            `Reranker: <b>${r.rerankerScore != null ? r.rerankerScore.toFixed(3) : '未触发'}</b>`,
            `TTFT / 耗时: <b>${formatDurationMs(r.ttftMs)} / ${formatDurationMs(r.latencyMs)}</b>`,
          ].join('<br/>');
        },
      },
      legend: {
        top: 0,
        right: 0,
        textStyle: { color: textMuted, fontSize: 11 },
      },
      grid: { left: 42, right: 20, top: 34, bottom: 28 },
      xAxis: {
        type: 'value',
        name: '相似度',
        min: 0.35,
        max: 1.02,
        nameTextStyle: { color: textMuted, fontSize: 11 },
        splitLine: { lineStyle: { color: gridLine } },
        axisLabel: { color: textMuted, fontSize: 11 },
      },
      yAxis: {
        type: 'value',
        name: '风险值',
        min: 0,
        max: 0.8,
        nameTextStyle: { color: textMuted, fontSize: 11 },
        splitLine: { lineStyle: { color: gridLine } },
        axisLabel: { color: textMuted, fontSize: 11 },
      },
      series: groups.map((g, idx) => ({
        name: g,
        type: 'scatter',
        symbolSize: (val: unknown) => {
          const arr = val as number[];
          const tok = arr[2] || 400;
          return Math.min(18, Math.max(6, Math.sqrt(tok) / 4));
        },
        itemStyle: {
          color: routePalette[g],
          opacity: 0.82,
        },
        data: scatterPoints
          .filter((pt) => pt.route === g)
          .map((pt) => ({
            value: [Number(pt.similarityScore.toFixed(4)), Number(pt.riskScore.toFixed(4)), pt.totalTokens],
            raw: pt,
          })),
        ...(idx === 0
          ? {
              markLine: {
                silent: true,
                symbol: 'none',
                lineStyle: { type: 'dashed', color: 'rgba(245, 158, 11, 0.55)', width: 1 },
                label: { color: textMuted, fontSize: 10 },
                data: [
                  { xAxis: 0.78, name: 'L2阈值 0.78' },
                  { yAxis: 0.22, name: 'CRC风险门限 0.22' },
                ],
              },
            }
          : {}),
      })),
    };
  }, [scatterPoints, textMuted, gridLine, tooltipBg, tooltipText]);

  const rankedEntities = useMemo(() => {
    if (rankTab === 'model') {
      return models.map((m) => ({
        key: m.model,
        label: m.model,
        requests: m.requests,
        totalTokens: m.totalTokens,
        savedTokens: m.savedTokens,
        costUsd: m.costUsd,
        savingsUsd: m.savingsUsd,
        hitRatePct: m.hitRatePct,
      }));
    }
    if (rankTab === 'tenant') {
      return tenants.map((t) => ({
        key: t.tenantId || 'default',
        label: t.tenantId || 'default',
        requests: t.requests,
        totalTokens: t.totalTokens,
        savedTokens: t.savedTokens,
        costUsd: t.costUsd,
        savingsUsd: t.savingsUsd,
        hitRatePct: t.hitRatePct,
      }));
    }
    return accounts.map((a) => ({
      key: a.account || 'anonymous',
      label: a.account || 'anonymous',
      requests: a.requests,
      totalTokens: a.totalTokens,
      savedTokens: a.savedTokens,
      costUsd: a.costUsd,
      savingsUsd: a.savingsUsd,
      hitRatePct: a.hitRatePct,
    }));
  }, [rankTab, accounts, models, tenants]);

  const maxRankTokens = Math.max(1, ...rankedEntities.map((e) => e.totalTokens));
  const promptPct = summary.totalTokens > 0 ? Math.round((summary.promptTokens / summary.totalTokens) * 100) : 0;
  const completionPct = summary.totalTokens > 0 ? 100 - promptPct : 0;
  const savedTotalTokens = summary.cachedTokens + summary.outputTokensSaved;

  return (
    <div className="space-y-5">
      {(!meta.exists || !meta.tableExists || meta.rowCount === 0) && (
        <motion.div
          initial={{ opacity: 0, y: -8 }}
          animate={{ opacity: 1, y: 0 }}
          className="glass-card rounded-2xl p-4 sm:p-5 border border-cyan-500/30 flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4"
        >
          <div className="flex items-start gap-3.5">
            <div className="h-10 w-10 rounded-xl bg-cyan-500/15 border border-cyan-400/30 flex items-center justify-center shrink-0 text-cyan-400">
              <Database className="w-5 h-5" />
            </div>
            <div>
              <div className="font-semibold text-sm flex items-center gap-2">
                <span>{!meta.exists ? '当前尚未检测到 SQLite 审计库文件' : 'SQLite 数据库已连接，暂无请求记录'}</span>
                <span className="text-[11px] font-mono px-2 py-0.5 rounded-full bg-cyan-500/15 text-cyan-300 border border-cyan-500/20">
                  直连模式
                </span>
              </div>
              <p className="text-xs text-slate-400 mt-1 font-mono break-all">{meta.path}</p>
              <p className="text-xs text-slate-400 mt-1">
                当 Rust 网关（edkvm-server）收到请求后会自动写入真实记录；你也可以先初始化空库，或生成一份独立的沙盒演示库立即体验全景图表。
              </p>
            </div>
          </div>
          <div className="flex flex-wrap items-center gap-2.5 shrink-0">
            {!meta.exists && (
              <button
                onClick={onInitDb}
                disabled={busyAction !== null}
                className="px-3.5 py-2 rounded-xl text-xs font-medium bg-slate-800/80 hover:bg-slate-700/80 text-slate-100 border border-slate-600/50 transition cursor-pointer disabled:opacity-50"
              >
                {busyAction === 'init' ? '初始化中...' : '初始化空表结构'}
              </button>
            )}
            <button
              onClick={onCreateDemoDb}
              disabled={busyAction !== null}
              className="px-4 py-2 rounded-xl text-xs font-semibold bg-gradient-to-r from-cyan-500 to-emerald-500 hover:brightness-110 text-slate-950 shadow-lg shadow-cyan-500/20 transition cursor-pointer disabled:opacity-50 flex items-center gap-1.5"
            >
              <Sparkles className="w-3.5 h-3.5" />
              {busyAction === 'demo' ? '生成演示数据中...' : '生成并预览 420 条演示沙盒'}
            </button>
          </div>
        </motion.div>
      )}

      {/* Hero Bento Grid */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-5">
        {/* Left Main Panorama Card */}
        <motion.section
          initial={{ opacity: 0, y: 10 }}
          animate={{ opacity: 1, y: 0 }}
          className="xl:col-span-8 glass-card rounded-3xl p-5 sm:p-6 relative overflow-hidden"
        >
          <div className="flex flex-wrap items-center justify-between gap-2 pb-4 border-b border-slate-500/15">
            <div className="flex items-center gap-2.5">
              <span className="h-2.5 w-2.5 rounded-full bg-emerald-400 shadow-[0_0_10px_#10b981]" />
              <h2 className="text-sm font-semibold tracking-wide">用量调度与语义缓存全景</h2>
              <span className="text-[11px] font-mono px-2 py-0.5 rounded-md bg-emerald-500/10 text-emerald-400 border border-emerald-500/20">
                {meta.journalMode.toUpperCase()} · {meta.rowCount.toLocaleString()} rows
              </span>
            </div>
            <div className="text-xs text-slate-400 flex items-center gap-3">
              <span>周期: <strong className="text-slate-200 dark:text-slate-200">{overview.window.toUpperCase()}</strong></span>
              <span>平均延迟: <strong className="font-mono text-cyan-400">{formatDurationMs(summary.avgLatencyMs)}</strong></span>
            </div>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-12 gap-6 pt-5 items-center">
            {/* Column 1: Total Tokens & Model Share */}
            <div className="md:col-span-4 space-y-4">
              <div>
                <div className="text-xs text-slate-400 font-medium">总消耗量 (SQLite 实时聚合)</div>
                <div className="mt-1 flex items-baseline gap-2">
                  <span className="text-4xl font-bold tracking-tight tabular-nums bg-gradient-to-r from-cyan-300 via-emerald-300 to-teal-200 bg-clip-text text-transparent">
                    {formatCompactNumber(summary.totalTokens)}
                  </span>
                  <span className="text-xs text-slate-400 font-medium">Tokens</span>
                </div>
                <div className="mt-2 flex flex-wrap items-center gap-1.5 text-[11px]">
                  <span className="px-2 py-0.5 rounded-md bg-slate-500/10 text-slate-300 font-mono">
                    入: {formatCompactNumber(summary.promptTokens)} ({promptPct}%)
                  </span>
                  <span className="px-2 py-0.5 rounded-md bg-slate-500/10 text-slate-300 font-mono">
                    出: {formatCompactNumber(summary.completionTokens)} ({completionPct}%)
                  </span>
                  <span className="px-2 py-0.5 rounded-md bg-emerald-500/15 text-emerald-300 border border-emerald-500/25 font-mono">
                    缓存省: {formatCompactNumber(savedTotalTokens)} ({summary.tokenHitRatePct.toFixed(1)}%)
                  </span>
                </div>
              </div>

              {/* Model Breakdown List */}
              <div className="space-y-2.5 pt-2 border-t border-slate-500/15">
                {models.slice(0, 4).map((m, idx) => {
                  const pct = summary.totalTokens > 0 ? (m.totalTokens / summary.totalTokens) * 100 : 0;
                  const dotColor = MODEL_COLORS[idx % MODEL_COLORS.length];
                  return (
                    <div key={m.model} className="space-y-1">
                      <div className="flex items-center justify-between text-xs">
                        <div className="flex items-center gap-2 min-w-0">
                          <span className="h-2 w-2 rounded-full shrink-0" style={{ backgroundColor: dotColor }} />
                          <span className="font-mono truncate text-[11px]" title={m.model}>
                            {m.model}
                          </span>
                        </div>
                        <div className="flex items-center gap-2 font-mono text-[11px] shrink-0">
                          <span className="text-slate-400">{formatCompactNumber(m.totalTokens)}</span>
                          <span className="font-semibold w-9 text-right">{pct.toFixed(0)}%</span>
                        </div>
                      </div>
                      <div className="h-1 rounded-full bg-slate-500/15 overflow-hidden">
                        <div
                          className="h-full rounded-full transition-all duration-500"
                          style={{ width: `${Math.max(3, pct)}%`, backgroundColor: dotColor }}
                        />
                      </div>
                    </div>
                  );
                })}
                {models.length === 0 && (
                  <div className="text-xs text-slate-500 py-3">暂无模型消耗数据</div>
                )}
              </div>
            </div>

            {/* Column 2: Radial Burst Ring */}
            <div className="md:col-span-4 flex flex-col items-center justify-center relative">
              <div className="w-56 h-56 relative">
                <EChart option={radialOption} isDark={isDark} />
                <div className="pointer-events-none absolute inset-0 flex flex-col items-center justify-center text-center">
                  <div className="text-lg font-bold font-mono tabular-nums">
                    {formatCompactNumber(summary.totalTokens)}
                  </div>
                  <div className="text-[10px] tracking-[0.2em] text-slate-400 uppercase mt-0.5">SUMMARY</div>
                  <div className="text-[11px] font-mono text-emerald-400 mt-1 font-semibold">
                    {summary.hitRatePct.toFixed(1)}% 命中
                  </div>
                </div>
              </div>
            </div>

            {/* Column 3: Financial Savings & Cache Telemetry Ledger */}
            <div className="md:col-span-4 space-y-4 md:border-l md:border-slate-500/15 md:pl-5">
              <div>
                <div className="flex items-center justify-between text-xs text-slate-400">
                  <span>预估上游支出</span>
                  <span className="font-mono text-[11px] text-cyan-400">{summary.totalRequests.toLocaleString()} req</span>
                </div>
                <div className="mt-1 text-3xl font-bold font-mono tabular-nums text-indigo-400">
                  {formatUsd(summary.totalCostUsd)}
                </div>
                <div className="text-[11px] text-slate-400 font-mono mt-0.5">
                  均次 ~{formatUsd(summary.totalRequests > 0 ? summary.totalCostUsd / summary.totalRequests : 0)} / req
                </div>
              </div>

              <div className="pt-3 border-t border-slate-500/15">
                <div className="flex items-center justify-between text-xs text-slate-400">
                  <span>ED-KVM 缓存节省</span>
                  <span className="text-[11px] font-mono text-emerald-400">
                    净降本 {summary.netSavingsPct.toFixed(1)}%
                  </span>
                </div>
                <div className="mt-1 text-2xl font-bold font-mono tabular-nums text-emerald-400">
                  +{formatUsd(summary.totalSavingsUsd)}
                </div>
                <div className="mt-2 grid grid-cols-2 gap-2 text-[11px] font-mono">
                  <div className="rounded-lg bg-slate-500/10 px-2.5 py-1.5">
                    <div className="text-slate-400 text-[10px]">TTFT P95</div>
                    <div className="font-semibold text-cyan-300">{formatDurationMs(summary.p95TtftMs)}</div>
                  </div>
                  <div className="rounded-lg bg-slate-500/10 px-2.5 py-1.5">
                    <div className="text-slate-400 text-[10px]">耗时 P95</div>
                    <div className="font-semibold">{formatDurationMs(summary.p95LatencyMs)}</div>
                  </div>
                </div>
              </div>

              <div className="pt-2 flex items-center justify-between text-[11px]">
                <span className="text-slate-400 flex items-center gap-1.5">
                  <span className="h-1.5 w-1.5 rounded-full bg-emerald-400" />
                  SQLite 审计健康 · {summary.errorRequests === 0 ? '零异常' : `${summary.errorRequests} 条异常`}
                </span>
                <span className="font-mono text-slate-400">
                  Rerank {summary.rerankerCount}次
                </span>
              </div>
            </div>
          </div>
        </motion.section>

        {/* Right Card: Top Entities Switcher */}
        <motion.section
          initial={{ opacity: 0, y: 10 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ delay: 0.05 }}
          className="xl:col-span-4 glass-card rounded-3xl p-5 flex flex-col"
        >
          <div className="flex items-center justify-between gap-2 mb-4">
            <span className="text-xs font-semibold text-slate-400 uppercase tracking-wider">实体调度排行</span>
            <div className="inline-flex p-1 rounded-xl bg-slate-500/10 border border-slate-500/15">
              {(
                [
                  ['account', '账号'],
                  ['model', '模型'],
                  ['tenant', '租户'],
                ] as const
              ).map(([id, label]) => (
                <button
                  key={id}
                  onClick={() => setRankTab(id)}
                  className={`px-3 py-1 rounded-lg text-xs font-medium transition cursor-pointer ${
                    rankTab === id
                      ? 'bg-cyan-500/20 text-cyan-300 border border-cyan-500/30 shadow-sm'
                      : 'text-slate-400 hover:text-slate-200'
                  }`}
                >
                  {label}
                </button>
              ))}
            </div>
          </div>

          <div className="space-y-3 overflow-y-auto pr-1 flex-1 max-h-[310px]">
            {rankedEntities.map((item, idx) => {
              const barPct = (item.totalTokens / maxRankTokens) * 100;
              const badgeColor =
                idx === 0
                  ? 'bg-amber-400/20 text-amber-300 border-amber-400/40'
                  : idx === 1
                    ? 'bg-slate-300/20 text-slate-200 border-slate-400/30'
                    : idx === 2
                      ? 'bg-orange-400/20 text-orange-300 border-orange-400/30'
                      : 'bg-slate-500/15 text-slate-400 border-slate-500/20';

              return (
                <div
                  key={item.key}
                  className="rounded-2xl p-3 bg-slate-500/5 border border-slate-500/15 hover:border-cyan-500/30 transition"
                >
                  <div className="flex items-center justify-between gap-2">
                    <div className="flex items-center gap-2 min-w-0">
                      <span
                        className={`text-[11px] font-mono font-bold px-1.5 py-0.5 rounded-md border shrink-0 ${badgeColor}`}
                      >
                        #{idx + 1}
                      </span>
                      <span className="text-xs font-mono font-semibold truncate" title={item.label}>
                        {item.label}
                      </span>
                    </div>
                    <span className="text-xs font-bold font-mono text-cyan-300 shrink-0">
                      {formatCompactNumber(item.totalTokens)}
                    </span>
                  </div>

                  <div className="mt-2 h-1.5 rounded-full bg-slate-500/15 overflow-hidden">
                    <div
                      className="h-full rounded-full bg-gradient-to-r from-cyan-400 to-emerald-400"
                      style={{ width: `${Math.max(4, barPct)}%` }}
                    />
                  </div>

                  <div className="mt-2 flex items-center justify-between text-[11px] font-mono text-slate-400">
                    <span>
                      {item.requests} 次 · 命中{' '}
                      <strong className="text-emerald-400">{item.hitRatePct.toFixed(1)}%</strong>
                    </span>
                    <span className="text-emerald-400">省 {formatUsd(item.savingsUsd)}</span>
                  </div>
                </div>
              );
            })}
            {rankedEntities.length === 0 && (
              <div className="h-44 flex items-center justify-center text-xs text-slate-500">
                暂无记录可供排序
              </div>
            )}
          </div>
        </motion.section>
      </div>

      {/* Telemetry KPI Strip (6 Deep Engine Metrics) */}
      <div className="grid grid-cols-2 md:grid-cols-3 xl:grid-cols-6 gap-3.5">
        {[
          {
            icon: Zap,
            label: '直接命中 LOCAL_DIRECT',
            value: summary.directHits.toLocaleString(),
            sub: `占比 ${summary.totalRequests > 0 ? ((summary.directHits / summary.totalRequests) * 100).toFixed(1) : '0.0'}%`,
            accent: 'text-emerald-400 bg-emerald-500/15 border-emerald-500/25',
          },
          {
            icon: GitBranch,
            label: 'DAG 部分命中 PATCH',
            value: summary.partialHits.toLocaleString(),
            sub: `Path-B 锚点 ${formatCompactNumber(summary.pathBAnchorTokens)} tok`,
            accent: 'text-cyan-400 bg-cyan-500/15 border-cyan-500/25',
          },
          {
            icon: Flame,
            label: 'Reranker 精排触发',
            value: summary.rerankerCount.toLocaleString(),
            sub: `均分 ${summary.avgRerankerScore > 0 ? summary.avgRerankerScore.toFixed(3) : '--'}`,
            accent: 'text-violet-400 bg-violet-500/15 border-violet-500/25',
          },
          {
            icon: Layers,
            label: 'Singleflight 合并',
            value: summary.singleflightCount.toLocaleString(),
            sub: `去指代 ${summary.decontextualizedCount} 次`,
            accent: 'text-sky-400 bg-sky-500/15 border-sky-500/25',
          },
          {
            icon: ShieldAlert,
            label: '风险与门控拦截',
            value: `${summary.bypassCount + summary.roiBypassCount}`,
            sub: `CRC均值 ${summary.avgRiskScore.toFixed(3)} · λ ${summary.avgLambdaT.toFixed(2)}`,
            accent: 'text-amber-400 bg-amber-500/15 border-amber-500/25',
          },
          {
            icon: Cpu,
            label: '相似检索均分',
            value: summary.avgSimilarity > 0 ? summary.avgSimilarity.toFixed(3) : '0.000',
            sub: `Fail-Open ${summary.failOpenCount} · 跳过写回 ${summary.writebackSkippedCount}`,
            accent: 'text-pink-400 bg-pink-500/15 border-pink-500/25',
          },
        ].map((card) => {
          const Icon = card.icon;
          return (
            <div key={card.label} className="glass-card rounded-2xl p-4 flex flex-col justify-between gap-2">
              <div className="flex items-center justify-between gap-2">
                <span className="text-[11px] text-slate-400 font-medium truncate">{card.label}</span>
                <span className={`h-7 w-7 rounded-lg border flex items-center justify-center shrink-0 ${card.accent}`}>
                  <Icon className="w-3.5 h-3.5" />
                </span>
              </div>
              <div className="text-xl font-bold font-mono tabular-nums">{card.value}</div>
              <div className="text-[11px] text-slate-400 font-mono truncate">{card.sub}</div>
            </div>
          );
        })}
      </div>

      {/* Charts Row */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-5">
        <div className="xl:col-span-7 glass-card rounded-3xl p-5">
          <div className="flex items-center justify-between mb-3">
            <div className="flex items-center gap-2">
              <TrendingUp className="w-4 h-4 text-cyan-400" />
              <h3 className="text-sm font-semibold">路由命中吞吐与平均耗时趋势</h3>
            </div>
            <span className="text-[11px] text-slate-400 font-mono">堆叠路由 + 延迟折线</span>
          </div>
          <div className="h-72">
            <EChart option={timelineOption} isDark={isDark} />
          </div>
        </div>

        <div className="xl:col-span-5 glass-card rounded-3xl p-5">
          <div className="flex items-center justify-between mb-3">
            <div className="flex items-center gap-2">
              <Activity className="w-4 h-4 text-emerald-400" />
              <h3 className="text-sm font-semibold">语义相似度 × CRC 风险校准分布</h3>
            </div>
            <span className="text-[11px] text-slate-400 font-mono">近 240 次请求</span>
          </div>
          <div className="h-72">
            <EChart option={scatterOption} isDark={isDark} />
          </div>
        </div>
      </div>

      {/* Decision Stage Breakdown Table */}
      <div className="glass-card rounded-3xl p-5">
        <div className="flex items-center justify-between mb-3">
          <h3 className="text-sm font-semibold">决策阶段分布明细 (route × cache_tier × decision_stage)</h3>
          <span className="text-xs text-slate-400 font-mono">{routeBreakdown.length} 组路径</span>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-500/15 text-slate-400 font-medium">
                <th className="py-2.5 pr-4">路由 Route</th>
                <th className="py-2.5 pr-4">缓存层级 Cache Tier</th>
                <th className="py-2.5 pr-4">决策阶段 Decision Stage</th>
                <th className="py-2.5 pr-4 text-right">请求次数</th>
                <th className="py-2.5 pr-4 text-right">总 Tokens</th>
                <th className="py-2.5 text-right">节省金额</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-500/10 font-mono">
              {routeBreakdown.map((r, i) => (
                <tr key={`${r.route}-${r.cacheTier}-${r.decisionStage}-${i}`} className="hover:bg-slate-500/5">
                  <td className="py-2.5 pr-4 font-semibold">
                    <span
                      className={`px-2 py-0.5 rounded-md text-[11px] ${
                        r.route === 'LOCAL_DIRECT'
                          ? 'bg-emerald-500/15 text-emerald-400'
                          : r.route === 'SURGICAL_PATCH'
                            ? 'bg-cyan-500/15 text-cyan-400'
                            : r.route === 'ERROR'
                              ? 'bg-rose-500/15 text-rose-400'
                              : 'bg-indigo-500/15 text-indigo-300'
                      }`}
                    >
                      {r.route}
                    </span>
                  </td>
                  <td className="py-2.5 pr-4 text-slate-300">{r.cacheTier}</td>
                  <td className="py-2.5 pr-4 text-slate-300">{r.decisionStage}</td>
                  <td className="py-2.5 pr-4 text-right">{r.requests.toLocaleString()}</td>
                  <td className="py-2.5 pr-4 text-right">{formatCompactNumber(r.totalTokens)}</td>
                  <td className="py-2.5 text-right text-emerald-400">+{formatUsd(r.savingsUsd)}</td>
                </tr>
              ))}
              {routeBreakdown.length === 0 && (
                <tr>
                  <td colSpan={6} className="py-6 text-center text-slate-500">
                    暂无路由阶段记录
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
