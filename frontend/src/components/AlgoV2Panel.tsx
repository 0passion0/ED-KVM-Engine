import React, { useEffect, useState } from 'react';
import { CheckCircle2, Play, RotateCw, XCircle } from 'lucide-react';
import { edkvmApi } from '../api/client';
import type {
  AlgoV2BenchmarkReport,
  EcrcDriftReport,
  MirasPoisonReport,
  TopologicalRegime,
} from '../types/edkvm';

function formatRegime(regime: TopologicalRegime): { label: string; colorClass: string } {
  switch (regime) {
    case 'CONSISTENT':
      return { label: 'CONSISTENT · 全局一致', colorClass: 'text-emerald-700' };
    case 'MISSING_BRIDGE':
      return { label: 'MISSING_BRIDGE · 缺失桥接孤岛', colorClass: 'text-amber-700' };
    case 'CONTRADICTION_CYCLE':
      return { label: 'CONTRADICTION_CYCLE · 矛盾闭环', colorClass: 'text-red-700' };
  }
}

function EcrcDriftChart({ report }: { report: EcrcDriftReport }) {
  const pts = report.trajectory;
  const width = 560;
  const height = 220;
  const padL = 44;
  const padR = 18;
  const padT = 18;
  const padB = 30;
  const innerW = width - padL - padR;
  const innerH = height - padT - padB;

  const maxStep = Math.max(1, pts.length);
  const xOf = (step: number) => padL + ((step - 1) / Math.max(1, maxStep - 1)) * innerW;
  const yOfIntel = (val: number) => padT + (1 - Math.max(0, Math.min(1, val))) * innerH;

  const buildPath = (extractor: (p: (typeof pts)[number]) => number) =>
    pts
      .map((p, idx) => `${idx === 0 ? 'M' : 'L'} ${xOf(p.step).toFixed(1)} ${yOfIntel(extractor(p)).toFixed(1)}`)
      .join(' ');

  const shiftX = xOf(report.shiftStartStep);
  const redLineY = yOfIntel(0.94);

  return (
    <div className="bg-white border border-slate-200 rounded-lg p-4">
      <div className="flex flex-wrap items-baseline justify-between gap-2 mb-3">
        <div>
          <h3 className="text-sm font-semibold text-slate-900">
            e-CRC 鞅漂移保护曲线（滚动等效智力）
          </h3>
          <p className="text-xs text-slate-500 mt-0.5">
            第 {report.shiftStartStep} 步注入突发分布漂移，对比 v1 滑窗 OCRC 与 v2 Ville 赌注 E-Process
          </p>
        </div>
        <div className="flex items-center gap-4 text-xs font-mono">
          <span className="text-blue-700 font-semibold">— v2 e-CRC</span>
          <span className="text-slate-400">— v1 OCRC</span>
          <span className="text-red-600">- - 94% 红线</span>
        </div>
      </div>

      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="w-full h-[220px]"
        role="img"
        aria-label="Anytime-Valid e-CRC vs v1 OCRC rolling intelligence under sudden distribution shift"
      >
        {[1.0, 0.75, 0.5, 0.25, 0.0].map((tick) => {
          const y = yOfIntel(tick);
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

        <rect
          x={shiftX}
          y={padT}
          width={width - padR - shiftX}
          height={innerH}
          fill="#FEF2F2"
          opacity={0.55}
        />
        <line
          x1={shiftX}
          y1={padT}
          x2={shiftX}
          y2={height - padB}
          stroke="#DC2626"
          strokeWidth={1.2}
          strokeDasharray="4 3"
        />
        <text
          x={shiftX + 5}
          y={padT + 12}
          className="font-mono text-[10px]"
          fill="#B91C1C"
        >
          突发分布漂移 (t={report.shiftStartStep})
        </text>

        <line
          x1={padL}
          y1={redLineY}
          x2={width - padR}
          y2={redLineY}
          stroke="#DC2626"
          strokeWidth={1}
          strokeDasharray="3 3"
          opacity={0.7}
        />

        <path
          d={buildPath((p) => p.v1RollingIntel)}
          fill="none"
          stroke="#94A3B8"
          strokeWidth={2}
        />
        <path
          d={buildPath((p) => p.v2RollingIntel)}
          fill="none"
          stroke="#1D4ED8"
          strokeWidth={2.4}
        />

        {[1, 15, 30, 45, 60].map((s) => (
          <text
            key={s}
            x={xOf(s)}
            y={height - 10}
            textAnchor="middle"
            className="font-mono text-[10px]"
            fill="#64748B"
          >
            t={s}
          </text>
        ))}
      </svg>

      <div className="mt-2 pt-2.5 border-t border-slate-100 grid grid-cols-3 gap-3 text-xs">
        <div>
          <span className="text-slate-500">截断响应步数</span>
          <div className="font-mono font-semibold text-slate-900 tabular-nums mt-0.5">
            v1: {report.v1StepsToProtect} 步 → v2: <span className="text-blue-700">{report.v2StepsToProtect} 步</span>
          </div>
        </div>
        <div>
          <span className="text-slate-500">漂移后严重误判</span>
          <div className="font-mono font-semibold text-slate-900 tabular-nums mt-0.5">
            v1: {report.v1SevereErrors} 次 → v2: <span className="text-emerald-700">{report.v2SevereErrors} 次</span>
          </div>
        </div>
        <div>
          <span className="text-slate-500">Ville 鞅峰值 E_t</span>
          <div className="font-mono font-semibold text-slate-900 tabular-nums mt-0.5">
            {report.v2PeakEValue.toFixed(2)} / {report.eThreshold.toFixed(0)} ({report.v2DriftAlerts} 次熔断)
          </div>
        </div>
      </div>
    </div>
  );
}

function MirasPoisonChart({ report }: { report: MirasPoisonReport }) {
  const pts = report.trajectory;
  const width = 560;
  const height = 220;
  const padL = 48;
  const padR = 18;
  const padT = 18;
  const padB = 30;
  const innerW = width - padL - padR;
  const innerH = height - padT - padB;

  const maxStep = Math.max(1, pts.length);
  const maxMse = Math.max(
    0.5,
    ...pts.map((p) => Math.max(p.v1CleanMse, p.v2CleanMse))
  );
  const xOf = (step: number) => padL + ((step - 1) / Math.max(1, maxStep - 1)) * innerW;
  const yOfMse = (val: number) => padT + (1 - Math.min(val / maxMse, 1)) * innerH;

  const buildPath = (extractor: (p: (typeof pts)[number]) => number) =>
    pts
      .map((p, idx) => `${idx === 0 ? 'M' : 'L'} ${xOf(p.step).toFixed(1)} ${yOfMse(extractor(p)).toFixed(1)}`)
      .join(' ');

  return (
    <div className="bg-white border border-slate-200 rounded-lg p-4">
      <div className="flex flex-wrap items-baseline justify-between gap-2 mb-3">
        <div>
          <h3 className="text-sm font-semibold text-slate-900">
            MIRAS Huber 抗投毒记忆漂移曲线（干净记忆 MSE）
          </h3>
          <p className="text-xs text-slate-500 mt-0.5">
            20 步在线更新含 {report.poisonSteps} 次 16× 极端离群投毒（竖线处），δ={report.huberDelta}
          </p>
        </div>
        <div className="flex items-center gap-4 text-xs font-mono">
          <span className="text-emerald-700 font-semibold">— v2 MIRAS Huber</span>
          <span className="text-red-600">— v1 L2 MSE</span>
        </div>
      </div>

      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="w-full h-[220px]"
        role="img"
        aria-label="MIRAS Huber vs v1 L2 MSE clean recall error under adversarial outlier poisoning"
      >
        {[1.0, 0.66, 0.33, 0.0].map((frac) => {
          const val = maxMse * frac;
          const y = yOfMse(val);
          return (
            <g key={frac}>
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

        {pts
          .filter((p) => p.isPoison)
          .map((p) => {
            const x = xOf(p.step);
            return (
              <g key={p.step}>
                <line
                  x1={x}
                  y1={padT}
                  x2={x}
                  y2={height - padB}
                  stroke="#FCA5A5"
                  strokeWidth={1.5}
                  strokeDasharray="3 3"
                />
                <text
                  x={x}
                  y={padT + 10}
                  textAnchor="middle"
                  className="font-mono text-[9px]"
                  fill="#B91C1C"
                >
                  投毒
                </text>
              </g>
            );
          })}

        <path
          d={buildPath((p) => p.v1CleanMse)}
          fill="none"
          stroke="#DC2626"
          strokeWidth={2}
        />
        <path
          d={buildPath((p) => p.v2CleanMse)}
          fill="none"
          stroke="#047857"
          strokeWidth={2.4}
        />

        {[1, 5, 10, 15, 20].map((s) => (
          <text
            key={s}
            x={xOf(s)}
            y={height - 10}
            textAnchor="middle"
            className="font-mono text-[10px]"
            fill="#64748B"
          >
            t={s}
          </text>
        ))}
      </svg>

      <div className="mt-2 pt-2.5 border-t border-slate-100 grid grid-cols-3 gap-3 text-xs">
        <div>
          <span className="text-slate-500">投毒后干净记忆 MSE</span>
          <div className="font-mono font-semibold text-slate-900 tabular-nums mt-0.5">
            v1: {report.v1CleanMseAfter.toFixed(3)} → v2: <span className="text-emerald-700">{report.v2CleanMseAfter.toFixed(3)}</span>
          </div>
        </div>
        <div>
          <span className="text-slate-500">梯度尖峰削峰幅度</span>
          <div className="font-mono font-semibold text-slate-900 tabular-nums mt-0.5">
            -{report.gradSpikeReductionPct.toFixed(1)}% ({report.v1MaxGradSpike.toFixed(1)} → {report.v2MaxGradSpike.toFixed(1)})
          </div>
        </div>
        <div>
          <span className="text-slate-500">Huber 线性截断占比</span>
          <div className="font-mono font-semibold text-slate-900 tabular-nums mt-0.5">
            {(report.huberClampedRatio * 100).toFixed(1)}% 维度受限幅保护
          </div>
        </div>
      </div>
    </div>
  );
}

export const AlgoV2Panel: React.FC = () => {
  const [report, setReport] = useState<AlgoV2BenchmarkReport | null>(null);
  const [isRunning, setIsRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const runSuite = async () => {
    setIsRunning(true);
    setError(null);
    try {
      const data = await edkvmApi.runV2AlgoBenchmark();
      setReport(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'v2 高维算法实测运行失败');
    } finally {
      setIsRunning(false);
    }
  };

  useEffect(() => {
    void runSuite();
  }, []);

  return (
    <div className="space-y-5">
      <div className="bg-white border border-slate-200 rounded-lg p-5">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="max-w-3xl">
            <h2 className="text-base font-semibold text-slate-900">
              v2 高维代数与统计架构升级实测（v1 基线 vs. v2 实测对比）
            </h2>
            <p className="mt-1 text-xs text-slate-600 leading-relaxed">
              直接驱动 Rust 核心原语运行四项前沿数学验证：Clifford 几何外代数楔积{' '}
              <span className="font-mono">T^D × Λ²(R⁸)</span> 非交换有序绑定、MIRAS-Yaad Huber
              鲁棒注意力偏置 + Titans 惊讶度动量抗投毒、Anytime-Valid Ville 赌注鞅{' '}
              <span className="font-mono">e-CRC</span> 瞬时漂移截断，以及胞腔层{' '}
              <span className="font-mono">Betti (β₀, β₁) / H¹</span> 上同调分型与 CSP 反事实造梦对比学习。
            </p>
          </div>
          <button
            type="button"
            onClick={() => void runSuite()}
            disabled={isRunning}
            className="inline-flex items-center gap-1.5 px-4 py-2 text-xs font-medium text-white bg-blue-700 rounded-md hover:bg-blue-800 disabled:opacity-50 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            {isRunning ? (
              <RotateCw className="w-3.5 h-3.5 animate-spin" />
            ) : (
              <Play className="w-3.5 h-3.5" />
            )}
            {isRunning ? '正在执行四维实测...' : '重新运行 v1 vs v2 实测'}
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
      </div>

      {report && (
        <>
          {/* 4-column unified KPI strip */}
          <section
            aria-label="v2 Algorithmic Upgrade Summary"
            className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 bg-white border border-slate-200 rounded-lg divide-y sm:divide-y-0 sm:divide-x divide-slate-200"
          >
            <div className="p-4">
              <div className="text-xs font-medium text-slate-500">
                1. Clifford 楔积非交换分离
              </div>
              <div className="mt-1.5 flex items-baseline gap-2">
                <span className="font-mono text-2xl font-semibold text-emerald-700 tabular-nums">
                  {report.clifford.v2SeparatedCount}/{report.clifford.totalPairs}
                </span>
                <span className="text-xs font-mono text-slate-500 tabular-nums">
                  v1 误碰撞 {report.clifford.v1CollisionCount}/{report.clifford.totalPairs}
                </span>
              </div>
              <div className="mt-1 text-xs font-mono text-slate-600 tabular-nums">
                v1 {report.clifford.v1AvgFalseSim.toFixed(2)} → v2 楔积 {report.clifford.v2AvgBivectorSim.toFixed(2)}
              </div>
            </div>

            <div className="p-4">
              <div className="text-xs font-medium text-slate-500">
                2. MIRAS Huber 抗投毒降噪
              </div>
              <div className="mt-1.5 flex items-baseline gap-2">
                <span className="font-mono text-2xl font-semibold text-emerald-700 tabular-nums">
                  -{report.miras.poisoningErrorReductionPct.toFixed(1)}%
                </span>
                <span className="text-xs font-mono text-slate-500 tabular-nums">
                  记忆污染降幅
                </span>
              </div>
              <div className="mt-1 text-xs font-mono text-slate-600 tabular-nums">
                梯度峰值 -{report.miras.gradSpikeReductionPct.toFixed(1)}% · δ={report.miras.huberDelta}
              </div>
            </div>

            <div className="p-4">
              <div className="text-xs font-medium text-slate-500">
                3. e-CRC 鞅漂移截断提速
              </div>
              <div className="mt-1.5 flex items-baseline gap-2">
                <span className="font-mono text-2xl font-semibold text-blue-700 tabular-nums">
                  {report.ecrc.reactionSpeedupRatio.toFixed(1)}×
                </span>
                <span className="text-xs font-mono text-slate-500 tabular-nums">
                  漂移后智力 {(report.ecrc.v2PostShiftIntel * 100).toFixed(1)}%
                </span>
              </div>
              <div className="mt-1 text-xs font-mono text-slate-600 tabular-nums">
                v1 {(report.ecrc.v1PostShiftIntel * 100).toFixed(1)}% → v2 {(report.ecrc.v2PostShiftIntel * 100).toFixed(1)}%
              </div>
            </div>

            <div className="p-4">
              <div className="text-xs font-medium text-slate-500">
                4. Betti/H¹ 分型 & CSP 造梦
              </div>
              <div className="mt-1.5 flex items-baseline gap-2">
                <span className="font-mono text-2xl font-semibold text-emerald-700 tabular-nums">
                  {report.sheafCsp.marginGainRatio.toFixed(2)}×
                </span>
                <span className="text-xs font-mono text-slate-500 tabular-nums">
                  对比边界扩展
                </span>
              </div>
              <div className="mt-1 text-xs font-mono text-slate-600 tabular-nums">
                边界 {report.sheafCsp.marginBefore.toFixed(2)} → {report.sheafCsp.marginAfter.toFixed(2)} · 耗时 {report.durationMs.toFixed(1)}ms
              </div>
            </div>
          </section>

          {/* Side-by-side analytical SVG charts */}
          <div className="grid grid-cols-1 xl:grid-cols-2 gap-5">
            <EcrcDriftChart report={report.ecrc} />
            <MirasPoisonChart report={report.miras} />
          </div>

          {/* Experiment 1 detail table: Clifford non-commutative pairs */}
          <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
            <div className="px-4 py-3 border-b border-slate-200 flex flex-wrap items-center justify-between gap-2">
              <div>
                <h3 className="text-sm font-semibold text-slate-900">
                  实验一：Clifford 几何外代数楔积（因果 / 角色 / 流程反转测试）
                </h3>
                <p className="text-xs text-slate-500 mt-0.5">
                  v1 FHRR 相位叠加满足交换律导致正反语句相似度恒为 +1.000；v2 引入 28 维反对称双向量{' '}
                  <span className="font-mono">uᵢ ∧ uⱼ</span> 使顺序反转严格反号至 -1.000
                </p>
              </div>
              <div className="text-xs font-mono text-emerald-700 font-semibold">
                {report.clifford.passed ? 'PASS · 全部 6 组零碰撞分离' : 'CHECK'}
              </div>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse text-xs">
                <thead>
                  <tr className="bg-slate-50 border-b border-slate-200 text-slate-600 font-medium">
                    <th className="py-2.5 px-4">用例</th>
                    <th className="py-2.5 px-4">正向语句 (A → B)</th>
                    <th className="py-2.5 px-4">反转语句 (B → A)</th>
                    <th className="py-2.5 px-4 text-right font-mono">v1 FHRR</th>
                    <th className="py-2.5 px-4 text-right font-mono">v2 楔积 Λ²</th>
                    <th className="py-2.5 px-4 text-right font-mono">v2 复合相似度</th>
                    <th className="py-2.5 px-4">判定</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {report.clifford.cases.map((c) => (
                    <tr key={c.id} className="hover:bg-slate-50/70">
                      <td className="py-2.5 px-4 font-mono text-slate-500">{c.id}</td>
                      <td className="py-2.5 px-4 text-slate-900">{c.forwardLabel}</td>
                      <td className="py-2.5 px-4 text-slate-700">{c.reversedLabel}</td>
                      <td className="py-2.5 px-4 text-right font-mono tabular-nums text-red-600 font-medium">
                        {c.v1TorusSim.toFixed(4)}
                      </td>
                      <td className="py-2.5 px-4 text-right font-mono tabular-nums text-blue-700 font-semibold">
                        {c.v2BivectorSim.toFixed(4)}
                      </td>
                      <td className="py-2.5 px-4 text-right font-mono tabular-nums text-emerald-700 font-semibold">
                        {c.v2CompositeSim.toFixed(4)}
                      </td>
                      <td className="py-2.5 px-4">
                        <span className="inline-flex items-center gap-1 font-mono text-emerald-700">
                          {c.v2Separated ? (
                            <CheckCircle2 className="w-3.5 h-3.5 shrink-0" />
                          ) : (
                            <XCircle className="w-3.5 h-3.5 shrink-0 text-red-600" />
                          )}
                          {c.v2Separated ? '成功隔离' : '未分离'}
                        </span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>

          {/* Experiment 4: Betti/H1 topology + CSP counterfactual dreaming */}
          <div className="grid grid-cols-1 xl:grid-cols-12 gap-5">
            <section className="xl:col-span-7 bg-white border border-slate-200 rounded-lg overflow-hidden">
              <div className="px-4 py-3 border-b border-slate-200">
                <h3 className="text-sm font-semibold text-slate-900">
                  实验四 A：胞腔层 Betti 数 (β₀, β₁) 与 H¹ 上同调矛盾分型
                </h3>
                <p className="text-xs text-slate-500 mt-0.5">
                  超越单一标量阈值，拓扑区分“缺失知识桥接（β₀&gt;1）”与“不可约逻辑矛盾环（β₁&gt;0, H¹≠0）”
                </p>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-left border-collapse text-xs">
                  <thead>
                    <tr className="bg-slate-50 border-b border-slate-200 text-slate-600 font-medium">
                      <th className="py-2.5 px-4">拓扑场景</th>
                      <th className="py-2.5 px-3 text-right font-mono">β₀</th>
                      <th className="py-2.5 px-3 text-right font-mono">β₁</th>
                      <th className="py-2.5 px-3 text-right font-mono">H¹ 残余能</th>
                      <th className="py-2.5 px-4">检测分型</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {report.sheafCsp.topologyCases.map((tc) => {
                      const reg = formatRegime(tc.detectedRegime);
                      return (
                        <tr key={tc.id} className="hover:bg-slate-50/70">
                          <td className="py-2.5 px-4 text-slate-900 font-medium">{tc.label}</td>
                          <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-900">
                            {tc.betti0}
                          </td>
                          <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-900">
                            {tc.betti1}
                          </td>
                          <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-900">
                            {tc.harmonicH1Energy.toFixed(4)}
                          </td>
                          <td className={`py-2.5 px-4 font-mono font-medium ${reg.colorClass}`}>
                            {reg.label}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </section>

            <section className="xl:col-span-5 bg-white border border-slate-200 rounded-lg p-4 flex flex-col justify-between">
              <div>
                <h3 className="text-sm font-semibold text-slate-900">
                  实验四 B：CSP 反事实符号扰动离线造梦（{report.sheafCsp.dreamingRounds} 轮）
                </h3>
                <p className="text-xs text-slate-500 mt-0.5 leading-relaxed">
                  离线合成极性与阈值翻转的难负样本，通过对比排斥梯度（Hinge Repulsion）主动拉大合法截面与反事实违约截面的上边缘能量间隔。
                </p>

                <div className="mt-4 space-y-3 text-xs">
                  <div className="flex items-center justify-between py-2 border-b border-slate-100">
                    <span className="text-slate-600">合法截面能量 E(s⁺)</span>
                    <span className="font-mono tabular-nums text-slate-900">
                      {report.sheafCsp.consistentEnergyBefore.toFixed(4)} →{' '}
                      <strong className="text-emerald-700">
                        {report.sheafCsp.consistentEnergyAfter.toFixed(4)}
                      </strong>
                    </span>
                  </div>
                  <div className="flex items-center justify-between py-2 border-b border-slate-100">
                    <span className="text-slate-600">反事实负样本能量 E(s⁻)</span>
                    <span className="font-mono tabular-nums text-slate-900">
                      {report.sheafCsp.counterfactualEnergyBefore.toFixed(4)} →{' '}
                      <strong className="text-blue-700">
                        {report.sheafCsp.counterfactualEnergyAfter.toFixed(4)}
                      </strong>
                    </span>
                  </div>
                  <div className="flex items-center justify-between py-2">
                    <span className="text-slate-900 font-medium">安全对比边界 ΔE = E(s⁻) − E(s⁺)</span>
                    <span className="font-mono tabular-nums text-slate-900">
                      {report.sheafCsp.marginBefore.toFixed(4)} →{' '}
                      <strong className="text-emerald-700">
                        {report.sheafCsp.marginAfter.toFixed(4)} ({report.sheafCsp.marginGainRatio.toFixed(2)}×)
                      </strong>
                    </span>
                  </div>
                </div>
              </div>

              <div className="mt-4 pt-3 border-t border-slate-100 flex items-center justify-between text-xs font-mono">
                <span className="text-slate-500">运行标识：{report.runId}</span>
                <span className="text-emerald-700 font-semibold">
                  {report.passedUpgrades}/{report.totalUpgrades} 项升级验证通过
                </span>
              </div>
            </section>
          </div>
        </>
      )}
    </div>
  );
};
