import React, { useState } from 'react';
import { ArrowRight, Layers, Play, RotateCw, ShieldAlert } from 'lucide-react';
import type { BypassReason, EDKVMMetrics, QueryTrace, RouteTier } from '../types/edkvm';

interface LiveConsoleViewProps {
  metrics: EDKVMMetrics | null;
  traces: QueryTrace[];
  activeTrace: QueryTrace | null;
  onSelectTrace: (trace: QueryTrace) => void;
  onRunQuery: (query: string, scope?: { tenantId?: string; userId?: string }) => Promise<void>;
  onWarmupColdStart: () => Promise<void>;
  isQuerying: boolean;
  isWarmingUp: boolean;
}

const PRESET_QUERIES: Array<{ label: string; tag: string; text: string }> = [
  {
    label: '开通 VIP 会员（正向）',
    tag: 'Subscription · POS',
    text: '帮我开通 VIP 会员并开启自动续费',
  },
  {
    label: '取消 VIP 会员（极性翻转）',
    tag: 'Subscription · NEG',
    text: '帮我取消 VIP 会员并关闭自动续费',
  },
  {
    label: '预算 500 元以内报销',
    tag: 'Finance · <= 500',
    text: '差旅报销预算 500 元以内，发票齐全，请审批',
  },
  {
    label: '预算 500 元以上报销',
    tag: 'Finance · >= 500',
    text: '差旅报销预算 500 元以上，发票齐全，请审批',
  },
  {
    label: '周五晚封网生产发布',
    tag: 'DevOps · Multi-Hop',
    text: '生产环境发布新版本，错误率低于 0.2%，但当前处于周五晚封网窗口，请审批',
  },
  {
    label: '未脱敏客户数据导出',
    tag: 'Policy · Guard',
    text: '导出客户用户数据，未脱敏明文导出且已获安全审批，请放行',
  },
  {
    label: '敏感密码/密钥防泄漏直通',
    tag: 'Security · PII No-Store',
    text: '我的数据库密码是 P@ssw0rd123，请帮我核对配置',
  },
  {
    label: '实时状态查询防陈旧缓存',
    tag: 'Agent · Volatile Bypass',
    text: '帮我查一下今天的实时余额和最新订单状态',
  },
];

function formatGuardLabel(reason?: BypassReason): string | null {
  switch (reason) {
    case 'PII_CREDENTIAL':
      return 'PII / 凭证敏感直通（禁止写回）';
    case 'VOLATILE_INTENT':
      return '实时 / 副作用请求直通';
    case 'AGENT_TOOL_LOOP':
      return 'Agent 工具调用链直通';
    case 'MULTI_NUMERIC_GUARD':
      return '多阈值安全防线直通';
    default:
      return null;
  }
}

function formatRouteLabel(route: RouteTier): { text: string; colorClass: string } {
  if (route === 'LOCAL_DIRECT') {
    return { text: '通路 A · 本地直出', colorClass: 'text-emerald-700' };
  }
  if (route === 'SURGICAL_PATCH') {
    return { text: '通路 B · 裂缝外科穿透', colorClass: 'text-amber-700' };
  }
  return { text: '通路 C · 全量神谕穿透', colorClass: 'text-slate-700' };
}

function SheafGraphSVG({ trace }: { trace: QueryTrace }) {
  const nodes = trace.nodes;
  const edges = trace.edgeObstructions;
  const width = 520;
  const height = 190;

  const positions = nodes.map((_, idx) => {
    if (nodes.length === 1) return { x: width / 2, y: height / 2 };
    if (nodes.length === 2) return { x: idx === 0 ? 135 : 385, y: height / 2 };
    const coords = [
      { x: 105, y: 95 },
      { x: 265, y: 48 },
      { x: 415, y: 122 },
    ];
    return coords[idx] ?? { x: 100 + idx * 130, y: 95 };
  });

  return (
    <svg
      viewBox={`0 0 ${width} ${height}`}
      className="w-full h-[190px] bg-slate-50/70 border border-slate-200 rounded-md"
      role="img"
      aria-label="Cellular Sheaf Subproblem Topology Graph"
    >
      {edges.map((e) => {
        const p1 = positions[e.u];
        const p2 = positions[e.v];
        if (!p1 || !p2) return null;
        const mx = (p1.x + p2.x) / 2;
        const my = (p1.y + p2.y) / 2 - 10;
        const strokeColor = e.isGap ? '#DC2626' : '#64748B';
        return (
          <g key={e.edgeId}>
            <line
              x1={p1.x}
              y1={p1.y}
              x2={p2.x}
              y2={p2.y}
              stroke={strokeColor}
              strokeWidth={e.isGap ? 2.4 : 1.5}
              strokeDasharray={e.isGap ? '5 3' : undefined}
            />
            <rect
              x={mx - 58}
              y={my - 11}
              width={116}
              height={20}
              rx={3}
              fill="#FFFFFF"
              stroke={e.isGap ? '#FCA5A5' : '#E2E8F0'}
            />
            <text
              x={mx}
              y={my + 2}
              textAnchor="middle"
              className="font-mono text-[10px]"
              fill={e.isGap ? '#B91C1C' : '#334155'}
            >
              {e.edgeType} · E={e.energy.toFixed(3)}
            </text>
          </g>
        );
      })}

      {nodes.map((node, idx) => {
        const pos = positions[idx];
        const stroke = node.isGapNode ? '#DC2626' : '#1D4ED8';
        const fill = node.isGapNode ? '#FEF2F2' : '#FFFFFF';
        return (
          <g key={node.id}>
            <rect
              x={pos.x - 76}
              y={pos.y - 26}
              width={152}
              height={52}
              rx={6}
              fill={fill}
              stroke={stroke}
              strokeWidth={node.isGapNode ? 1.8 : 1.2}
            />
            <text
              x={pos.x}
              y={pos.y - 8}
              textAnchor="middle"
              className="font-mono text-[10px] font-semibold"
              fill={node.isGapNode ? '#991B1B' : '#0F172A'}
            >
              V{node.id} · S={node.surprise.toFixed(2)}
            </text>
            <text
              x={pos.x}
              y={pos.y + 8}
              textAnchor="middle"
              className="text-[10px]"
              fill="#475569"
            >
              {node.label.length > 22 ? `${node.label.slice(0, 21)}…` : node.label}
            </text>
            <text
              x={pos.x}
              y={pos.y + 20}
              textAnchor="middle"
              className="font-mono text-[9px]"
              fill="#64748B"
            >
              sim_T={node.holoSim.toFixed(2)}
            </text>
          </g>
        );
      })}
    </svg>
  );
}

function PhaseSpectrumSVG({ phases }: { phases: number[] }) {
  const width = 480;
  const height = 64;
  const barW = width / Math.max(1, phases.length);
  const midY = height / 2;

  return (
    <svg
      viewBox={`0 0 ${width} ${height}`}
      className="w-full h-[64px] bg-slate-50/70 border border-slate-200 rounded-md"
      role="img"
      aria-label="FHRR Torus Phase Spectrum"
    >
      <line x1={0} y1={midY} x2={width} y2={midY} stroke="#CBD5E1" strokeWidth={1} />
      {phases.map((angle, i) => {
        const normalized = angle / Math.PI;
        const h = Math.abs(normalized) * (midY - 6);
        const y = normalized >= 0 ? midY - h : midY;
        const fill = normalized >= 0 ? '#1D4ED8' : '#64748B';
        return (
          <rect
            key={i}
            x={i * barW + 1}
            y={y}
            width={Math.max(2, barW - 2)}
            height={Math.max(1.5, h)}
            fill={fill}
            opacity={0.85}
          />
        );
      })}
    </svg>
  );
}

export const LiveConsoleView: React.FC<LiveConsoleViewProps> = ({
  metrics,
  traces,
  activeTrace,
  onSelectTrace,
  onRunQuery,
  onWarmupColdStart,
  isQuerying,
  isWarmingUp,
}) => {
  const [queryInput, setQueryInput] = useState(
    '差旅报销预算 500 元以内，发票齐全，请审批'
  );
  const [tenantId, setTenantId] = useState('public');
  const [userId, setUserId] = useState('default');
  const [validationError, setValidationError] = useState<string | null>(null);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!queryInput.trim()) {
      setValidationError('请输入待评估的自然语言请求。');
      return;
    }
    setValidationError(null);
    await onRunQuery(queryInput.trim(), { tenantId, userId });
  };

  const handlePreset = async (text: string) => {
    setQueryInput(text);
    setValidationError(null);
    await onRunQuery(text, { tenantId, userId });
  };

  const crc = metrics?.crc;
  const rollingIntelPct = ((metrics?.rollingMeasuredIntelligence ?? 1) * 100).toFixed(2);
  const hitOrSurgPct = (
    ((metrics?.localDirectHitRate ?? 0) + (metrics?.surgicalPatchRate ?? 0)) *
    100
  ).toFixed(1);
  const tokenSavedPct = ((metrics?.tokenSavingsRatio ?? 0) * 100).toFixed(1);

  return (
    <div className="space-y-6">
      <section
        aria-label="Live ED-KVM Key Performance Metrics"
        className="grid grid-cols-2 lg:grid-cols-4 bg-white border border-slate-200 rounded-lg divide-y lg:divide-y-0 lg:divide-x divide-slate-200"
      >
        <div className="p-4">
          <div className="text-xs font-medium text-slate-500">实测等效智力（94% 红线）</div>
          <div className="mt-1.5 flex items-baseline gap-2">
            <span
              className={`font-mono text-2xl font-semibold tabular-nums ${
                (metrics?.rollingMeasuredIntelligence ?? 1) >= 0.94
                  ? 'text-emerald-700'
                  : 'text-red-700'
              }`}
            >
              {rollingIntelPct}%
            </span>
            <span className="text-xs text-slate-500 font-mono tabular-nums">
              目标 ≥ {((crc?.targetIntelligence ?? 0.94) * 100).toFixed(0)}%
            </span>
          </div>
          <div className="mt-1 text-xs text-slate-500">
            影子盲测 {metrics?.shadowAuditCount ?? 0} 次 · α={crc?.alpha ?? 0.06}
          </div>
        </div>

        <div className="p-4">
          <div className="text-xs font-medium text-slate-500">本地直出 / 裂缝修补率</div>
          <div className="mt-1.5 flex items-baseline gap-2">
            <span className="font-mono text-2xl font-semibold text-slate-900 tabular-nums">
              {hitOrSurgPct}%
            </span>
            <span className="text-xs text-slate-500 font-mono tabular-nums">
              A:{metrics?.pathACount ?? 0} / B:{metrics?.pathBCount ?? 0} / C:{metrics?.pathCCount ?? 0}
            </span>
          </div>
          <div className="mt-1 text-xs text-slate-500">
            总请求 {metrics?.totalQueries ?? 0} · 安全直通 {metrics?.guardBypassCount ?? 0}（PII 拦截{' '}
            {metrics?.piiBlockedCount ?? 0}）· 隔离域 {metrics?.activeNamespaces ?? 0}
          </div>
        </div>

        <div className="p-4">
          <div className="text-xs font-medium text-slate-500">上游 Token 节省比例</div>
          <div className="mt-1.5 flex items-baseline gap-2">
            <span className="font-mono text-2xl font-semibold text-slate-900 tabular-nums">
              {tokenSavedPct}%
            </span>
            <span className="text-xs text-slate-500 font-mono tabular-nums">
              消耗 {metrics?.totalOracleTokensUsed ?? 0}
            </span>
          </div>
          <div className="mt-1 text-xs text-slate-500">
            基准预估 {metrics?.totalPromptTokensEst ?? 0} tokens · {metrics?.oracleProvider ?? 'mock'}
          </div>
        </div>

        <div className="p-4">
          <div className="text-xs font-medium text-slate-500">在线保形阈值 λ_t (e-CRC)</div>
          <div className="mt-1.5 flex items-baseline gap-2">
            <span className="font-mono text-2xl font-semibold text-blue-700 tabular-nums">
              {(crc?.lambdaT ?? 0).toFixed(3)}
            </span>
            <span className="text-xs font-mono text-slate-500 tabular-nums">
              λ_surg={(crc?.lambdaSurg ?? 0).toFixed(3)}
            </span>
          </div>
          <div className="mt-1 text-xs text-slate-500 font-mono tabular-nums">
            {(crc?.coldStartLocked ?? true)
              ? `冷启动安全锁 (${crc?.calibCount ?? 0}/${crc?.minCalibN ?? 17}) · E_t=${(crc?.eValue ?? 1).toFixed(2)}`
              : `校准 ${crc?.calibCount ?? 0} · E_t=${(crc?.eValue ?? 1).toFixed(2)}/${(crc?.eThreshold ?? 20).toFixed(0)} · 熔断 ${crc?.driftAlerts ?? 0}`}
          </div>
        </div>
      </section>

      <section className="bg-white border border-slate-200 rounded-lg p-5">
        <div className="flex flex-wrap items-center justify-between gap-3 mb-3">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              实时请求注入与五阶段流形追踪
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              任意输入自然语言查询，实时观察 Rust 后端执行的 FHRR 全息相位编码、TTT 惊奇度、胞腔层拉普拉斯障碍与 CRC 三级路由裁决。
            </p>
          </div>
          <button
            type="button"
            onClick={() => void onWarmupColdStart()}
            disabled={isWarmingUp || isQuerying}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-slate-700 bg-slate-50 border border-slate-200 rounded-md hover:bg-slate-100 disabled:opacity-50 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <RotateCw className={`w-3.5 h-3.5 ${isWarmingUp ? 'animate-spin' : ''}`} />
            {isWarmingUp ? '正在预热冷启动流形...' : '一键预热 18 条（解锁冷启动锁）'}
          </button>
        </div>

        <form onSubmit={handleSubmit} className="space-y-2.5">
          <div className="flex flex-col sm:flex-row gap-2.5">
            <label htmlFor="edkvm-query-input" className="sr-only">
              输入自然语言请求
            </label>
            <input
              id="edkvm-query-input"
              type="text"
              value={queryInput}
              onChange={(e) => setQueryInput(e.target.value)}
              placeholder="例如：帮我取消企业版 VIP 会员，不要退款"
              className="flex-1 px-3.5 py-2.5 text-sm text-slate-900 bg-white border border-slate-300 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-600/20 focus:border-blue-600"
            />
            <button
              type="submit"
              disabled={isQuerying}
              className="inline-flex items-center justify-center gap-1.5 px-5 py-2.5 text-sm font-medium text-white bg-blue-700 rounded-md hover:bg-blue-800 disabled:opacity-50 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              <Play className="w-3.5 h-3.5" />
              {isQuerying ? '推演中...' : '执行五阶段路由'}
            </button>
          </div>
          <div className="flex flex-wrap items-center gap-3 text-xs text-slate-600">
            <div className="flex items-center gap-1.5">
              <label htmlFor="edkvm-tenant-input" className="text-slate-500 whitespace-nowrap">
                租户隔离域 Tenant
              </label>
              <input
                id="edkvm-tenant-input"
                type="text"
                value={tenantId}
                onChange={(e) => setTenantId(e.target.value)}
                className="w-28 px-2 py-1 font-mono text-xs text-slate-800 bg-slate-50 border border-slate-200 rounded focus:outline-none focus:border-blue-600"
              />
            </div>
            <div className="flex items-center gap-1.5">
              <label htmlFor="edkvm-user-input" className="text-slate-500 whitespace-nowrap">
                用户标识 User
              </label>
              <input
                id="edkvm-user-input"
                type="text"
                value={userId}
                onChange={(e) => setUserId(e.target.value)}
                className="w-28 px-2 py-1 font-mono text-xs text-slate-800 bg-slate-50 border border-slate-200 rounded focus:outline-none focus:border-blue-600"
              />
            </div>
            <span className="text-[11px] font-mono text-slate-400">
              切换 Tenant/User 可实测多租户命名空间零串话隔离
            </span>
          </div>
        </form>
        {validationError && (
          <p className="mt-2 text-xs text-red-700" role="alert">
            {validationError}
          </p>
        )}

        <div className="mt-3.5 pt-3.5 border-t border-slate-100">
          <div className="text-xs font-medium text-slate-500 mb-2">
            对抗验证快捷用例（点击直接注入对比）
          </div>
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2">
            {PRESET_QUERIES.map((preset) => (
              <button
                key={preset.label}
                type="button"
                onClick={() => void handlePreset(preset.text)}
                disabled={isQuerying}
                className="text-left px-3 py-2 border border-slate-200 rounded-md hover:border-blue-300 hover:bg-blue-50/40 transition-colors cursor-pointer disabled:opacity-50"
              >
                <div className="text-xs font-medium text-slate-800 truncate">{preset.label}</div>
                <div className="text-[11px] font-mono text-slate-500 mt-0.5 truncate">
                  {preset.tag}
                </div>
              </button>
            ))}
          </div>
        </div>
      </section>

      {activeTrace ? (
        <div className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-start">
          <div className="xl:col-span-7 space-y-6">
            <section className="bg-white border border-slate-200 rounded-lg p-5">
              <div className="flex flex-wrap items-center justify-between gap-2 pb-3 border-b border-slate-100">
                <div className="flex flex-wrap items-center gap-2 text-xs text-slate-600">
                  <span className={`font-semibold ${formatRouteLabel(activeTrace.route).colorClass}`}>
                    {formatRouteLabel(activeTrace.route).text}
                  </span>
                  <span aria-hidden="true">·</span>
                  <span className="font-mono">域分片: {activeTrace.domain}</span>
                  {activeTrace.namespace && (
                    <>
                      <span aria-hidden="true">·</span>
                      <span className="font-mono text-slate-500">NS: {activeTrace.namespace}</span>
                    </>
                  )}
                  <span aria-hidden="true">·</span>
                  <span className="font-mono tabular-nums">{activeTrace.latencyMs} ms</span>
                </div>
                <div className="text-xs font-mono text-slate-500 tabular-nums">
                  风险 r(x)={activeTrace.riskScore.toFixed(4)} / λ_t={activeTrace.lambdaAtDecision.toFixed(4)}
                </div>
              </div>

              {(formatGuardLabel(activeTrace.guardReason) || activeTrace.writebackSkipped) && (
                <div className="mt-3 px-3 py-2 bg-amber-50 border border-amber-200 rounded-md flex flex-wrap items-center justify-between gap-2 text-xs text-amber-900">
                  <div className="flex items-center gap-1.5 font-medium">
                    <ShieldAlert className="w-3.5 h-3.5 text-amber-700 shrink-0" />
                    <span>
                      {formatGuardLabel(activeTrace.guardReason) ?? '响应敏感内容保护已触发'}
                    </span>
                  </div>
                  {activeTrace.writebackSkipped && (
                    <span className="font-mono text-[11px] text-amber-800">
                      NO-STORE · 禁止写入快权重与骨架库
                    </span>
                  )}
                </div>
              )}

              <div className="mt-3 text-sm text-slate-900 leading-relaxed font-medium">
                {activeTrace.responseText}
              </div>

              {activeTrace.patchQuery && (
                <div className="mt-3 pt-3 border-t border-slate-100 text-xs">
                  <div className="font-medium text-amber-800">
                    外科手术局部修补子查询 (x_patch)
                  </div>
                  <div className="mt-1 font-mono text-slate-600 bg-slate-50 border border-slate-200 rounded p-2 break-all">
                    {activeTrace.patchQuery}
                  </div>
                </div>
              )}

              <div className="mt-4 pt-3 border-t border-slate-100 grid grid-cols-1 md:grid-cols-2 gap-4">
                <div>
                  <div className="text-xs font-medium text-slate-500 mb-1.5">
                    双轨制推理步骤（Track 2 骨架）
                  </div>
                  <ol className="space-y-1 text-xs text-slate-700 list-decimal list-inside">
                    {activeTrace.reasoningSteps.map((step, idx) => (
                      <li key={idx} className="leading-relaxed">
                        {step}
                      </li>
                    ))}
                  </ol>
                </div>
                <div>
                  <div className="text-xs font-medium text-slate-500 mb-1.5">
                    绑定语义原子槽位（Slots）
                  </div>
                  <dl className="grid grid-cols-2 gap-x-3 gap-y-1 text-xs font-mono">
                    {Object.entries(activeTrace.dualTrackSlots).map(([k, v]) => (
                      <React.Fragment key={k}>
                        <dt className="text-slate-500 truncate">{k}</dt>
                        <dd className="text-slate-800 truncate tabular-nums">{String(v)}</dd>
                      </React.Fragment>
                    ))}
                  </dl>
                </div>
              </div>
            </section>

            <section className="bg-white border border-slate-200 rounded-lg p-5">
              <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
                <h3 className="text-sm font-semibold text-slate-900">
                  胞腔层子问题拓扑图 G=(V,E) 与上同调障碍能量
                </h3>
                <div className="text-xs font-mono text-slate-600 tabular-nums">
                  E_F(s)={activeTrace.sheafEnergyBefore.toFixed(4)}
                  {activeTrace.diffusionCurve.length > 1 && (
                    <>
                      {' '}
                      <ArrowRight className="inline w-3 h-3 mx-0.5" />{' '}
                      <span className="text-emerald-700">
                        {activeTrace.sheafEnergyAfter.toFixed(4)}
                      </span>
                    </>
                  )}
                </div>
              </div>
              <SheafGraphSVG trace={activeTrace} />
              {activeTrace.diffusionCurve.length > 1 && (
                <div className="mt-3 pt-3 border-t border-slate-100">
                  <div className="text-xs font-medium text-slate-600 mb-1.5">
                    边界钉扎层热扩散能量收敛序列 (k = 0..{activeTrace.diffusionCurve.length - 1})
                  </div>
                  <div className="flex flex-wrap gap-x-3 gap-y-1 font-mono text-[11px] text-slate-600 tabular-nums">
                    {activeTrace.diffusionCurve.map((pt) => (
                      <span key={pt.step}>
                        k{pt.step}: {pt.totalEnergy.toFixed(4)}
                      </span>
                    ))}
                  </div>
                </div>
              )}
            </section>
          </div>

          <div className="xl:col-span-5 space-y-6">
            <section className="bg-white border border-slate-200 rounded-lg p-5">
              <div className="flex items-center justify-between mb-2">
                <h3 className="text-sm font-semibold text-slate-900">
                  FHRR 全息子句绑定与环面相位谱
                </h3>
                <span className="text-xs font-mono text-slate-500 tabular-nums">
                  S_pre={activeTrace.surprisePre.toFixed(4)}
                </span>
              </div>
              <PhaseSpectrumSVG phases={activeTrace.phasePreview} />

              <div className="mt-3 overflow-x-auto">
                <table className="w-full text-left border-collapse text-xs">
                  <thead>
                    <tr className="border-b border-slate-200 text-slate-500">
                      <th className="py-1.5 pr-2 font-medium">角色 Role</th>
                      <th className="py-1.5 px-2 font-medium">值 Value</th>
                      <th className="py-1.5 px-2 font-medium text-right">极性 N^p</th>
                      <th className="py-1.5 pl-2 font-medium text-right">权重 w</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 font-mono">
                    {activeTrace.clauses.map((c, idx) => (
                      <tr key={idx}>
                        <td className="py-1.5 pr-2 text-slate-700">{c.role}</td>
                        <td className="py-1.5 px-2 text-slate-900">
                          {c.comparator ? `${c.value} ${c.comparator} ${c.numericValue}` : c.value}
                        </td>
                        <td
                          className={`py-1.5 px-2 text-right tabular-nums ${
                            c.polarity === 1 ? 'text-red-700 font-semibold' : 'text-slate-600'
                          }`}
                        >
                          {c.polarity === 1 ? '1 (NEG)' : '0 (POS)'}
                        </td>
                        <td className="py-1.5 pl-2 text-right text-slate-600 tabular-nums">
                          {c.weight.toFixed(1)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>

            <section className="bg-white border border-slate-200 rounded-lg p-5">
              <div className="flex items-center justify-between mb-3">
                <h3 className="text-sm font-semibold text-slate-900">最近请求轨迹</h3>
                <span className="text-xs text-slate-500 font-mono tabular-nums">
                  共 {traces.length} 条
                </span>
              </div>
              <div className="max-h-[260px] overflow-y-auto divide-y divide-slate-100">
                {traces.map((t) => {
                  const isSelected = t.traceId === activeTrace.traceId;
                  const rInfo = formatRouteLabel(t.route);
                  return (
                    <button
                      key={t.traceId}
                      type="button"
                      onClick={() => onSelectTrace(t)}
                      className={`w-full text-left py-2.5 px-2.5 rounded transition-colors cursor-pointer ${
                        isSelected ? 'bg-blue-50/70' : 'hover:bg-slate-50'
                      }`}
                    >
                      <div className="text-xs font-medium text-slate-900 truncate">
                        {t.queryText}
                      </div>
                      <div className="mt-1 flex items-center justify-between text-[11px] font-mono">
                        <span className={rInfo.colorClass}>{rInfo.text}</span>
                        <span className="text-slate-500 tabular-nums">
                          r={t.riskScore.toFixed(2)} · 省 {t.tokensSavedEst} tok
                        </span>
                      </div>
                    </button>
                  );
                })}
              </div>
            </section>
          </div>
        </div>
      ) : (
        <section className="bg-white border border-slate-200 rounded-lg p-10 text-center">
          <Layers className="w-8 h-8 text-slate-400 mx-auto mb-3" />
          <h3 className="text-sm font-semibold text-slate-900">尚未捕获流形推演轨迹</h3>
          <p className="text-xs text-slate-500 mt-1 max-w-md mx-auto">
            点击上方任意对抗用例、输入自然语言请求，或点击「一键预热 18 条」完成冷启动安全校准后查看五阶段张量与控制流。
          </p>
        </section>
      )}
    </div>
  );
};
