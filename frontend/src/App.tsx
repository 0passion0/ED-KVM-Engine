import React, { useState } from 'react';
import {
  Activity,
  BarChart3,
  Cpu,
  Menu,
  Play,
  ShieldCheck,
  Sliders,
  X,
} from 'lucide-react';
import { LiveConsoleView } from './components/LiveConsoleView';
import { BenchmarkView } from './components/BenchmarkView';
import { HardeningAuditPanel } from './components/HardeningAuditPanel';
import { AlgoV2Panel } from './components/AlgoV2Panel';
import { ZeroShotDistillPanel } from './components/ZeroShotDistillPanel';
import { ScaleMemoryV4Panel } from './components/ScaleMemoryV4Panel';
import { ConcurrencyV5Panel } from './components/ConcurrencyV5Panel';
import { HybridSemanticV6Panel } from './components/HybridSemanticV6Panel';
import { PrimitivesLabView } from './components/PrimitivesLabView';
import { GatewayConfigView } from './components/GatewayConfigView';
import { useEdkvmWorkspace } from './hooks/useEdkvmWorkspace';

type NavTab = 'console' | 'hardening' | 'benchmark' | 'primitives' | 'gateway';
type VerificationSubTab =
  | 'v6-hybrid'
  | 'v5-concurrency'
  | 'v4-scale'
  | 'zero-shot'
  | 'v2-algo'
  | 'security-agent';

const NAV_ITEMS: Array<{
  id: NavTab;
  label: string;
  breadcrumb: string;
  icon: React.FC<{ className?: string }>;
}> = [
  { id: 'console', label: '实时流形控制台', breadcrumb: 'Live Manifold Console', icon: Activity },
  { id: 'hardening', label: '算法与安全实测', breadcrumb: 'v2 Algo & Security Audit', icon: ShieldCheck },
  { id: 'benchmark', label: '64 条对抗评测', breadcrumb: 'Adversarial Benchmark', icon: BarChart3 },
  { id: 'primitives', label: '原语诊断与持久化', breadcrumb: 'Primitives & Persistence', icon: Cpu },
  { id: 'gateway', label: 'OpenAI 网关与调参', breadcrumb: 'Gateway & Tuning', icon: Sliders },
];

export default function App() {
  const [activeTab, setActiveTab] = useState<NavTab>('hardening');
  const [verificationSubTab, setVerificationSubTab] =
    useState<VerificationSubTab>('v6-hybrid');
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  const {
    metrics,
    traces,
    activeTrace,
    setActiveTrace,
    benchmarkReport,
    isQuerying,
    isWarmingUp,
    isBenchmarking,
    globalError,
    clearError,
    refreshState,
    runQuery,
    warmupColdStart,
    runBenchmark,
    runPersistAction,
  } = useEdkvmWorkspace();

  const handleBenchmarkTrigger = async () => {
    setActiveTab('benchmark');
    await runBenchmark();
  };

  const currentNav = NAV_ITEMS.find((item) => item.id === activeTab)!;

  return (
    <div className="min-h-screen bg-[#F8FAFC] text-[#0F172A] flex">
      <aside className="hidden lg:flex lg:flex-col w-60 shrink-0 bg-white border-r border-slate-200">
        <div className="h-14 px-5 flex items-center border-b border-slate-200">
          <span className="font-display text-base font-bold tracking-tight text-slate-900 whitespace-nowrap">
            ED-KVM Engine
          </span>
        </div>

        <nav className="flex-1 p-3 space-y-1" aria-label="Primary Workspace Navigation">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = activeTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => setActiveTab(item.id)}
                className={`w-full flex items-center gap-2.5 px-3 py-2 text-sm font-medium rounded-md transition-colors whitespace-nowrap cursor-pointer ${
                  active
                    ? 'bg-blue-50 text-blue-700'
                    : 'text-slate-600 hover:text-slate-900 hover:bg-slate-50'
                }`}
              >
                <Icon className="w-4 h-4 shrink-0" />
                <span>{item.label}</span>
              </button>
            );
          })}
        </nav>

        <div className="p-4 border-t border-slate-200 text-xs text-slate-500 space-y-1 font-mono">
          <div>FHRR · TTT · Sheaf · CRC</div>
          <div className="tabular-nums">
            Red Line ≥ {((metrics?.crc.targetIntelligence ?? 0.94) * 100).toFixed(0)}%
          </div>
        </div>
      </aside>

      {mobileMenuOpen && (
        <div className="fixed inset-0 z-40 lg:hidden flex">
          <div
            className="fixed inset-0 bg-slate-900/30"
            onClick={() => setMobileMenuOpen(false)}
          />
          <aside className="relative z-50 w-64 bg-white h-full border-r border-slate-200 flex flex-col">
            <div className="h-14 px-4 flex items-center justify-between border-b border-slate-200">
              <span className="font-display text-base font-bold text-slate-900">
                ED-KVM Engine
              </span>
              <button
                type="button"
                aria-label="关闭导航菜单"
                onClick={() => setMobileMenuOpen(false)}
                className="p-1.5 text-slate-500 hover:text-slate-900"
              >
                <X className="w-5 h-5" />
              </button>
            </div>
            <nav className="p-3 space-y-1">
              {NAV_ITEMS.map((item) => {
                const Icon = item.icon;
                const active = activeTab === item.id;
                return (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => {
                      setActiveTab(item.id);
                      setMobileMenuOpen(false);
                    }}
                    className={`w-full flex items-center gap-2.5 px-3 py-2.5 text-sm font-medium rounded-md ${
                      active ? 'bg-blue-50 text-blue-700' : 'text-slate-600'
                    }`}
                  >
                    <Icon className="w-4 h-4 shrink-0" />
                    <span>{item.label}</span>
                  </button>
                );
              })}
            </nav>
          </aside>
        </div>
      )}

      <div className="flex-1 min-w-0 flex flex-col">
        <header className="h-14 bg-white border-b border-slate-200 px-4 lg:px-6 flex items-center justify-between gap-4 shrink-0">
          <div className="flex items-center gap-3 min-w-0">
            <button
              type="button"
              aria-label="打开导航菜单"
              onClick={() => setMobileMenuOpen(true)}
              className="lg:hidden p-1.5 text-slate-600 hover:text-slate-900 rounded"
            >
              <Menu className="w-5 h-5" />
            </button>
            <div className="flex items-center gap-2 text-sm truncate">
              <span className="text-slate-500 whitespace-nowrap">ED-KVM</span>
              <span className="text-slate-300" aria-hidden="true">/</span>
              <h1 className="font-semibold text-slate-900 truncate">{currentNav.label}</h1>
            </div>
          </div>

          <button
            type="button"
            onClick={() => void handleBenchmarkTrigger()}
            disabled={isBenchmarking}
            className="inline-flex items-center gap-1.5 px-4 py-2 text-xs font-medium text-white bg-blue-700 rounded-md hover:bg-blue-800 disabled:opacity-50 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <Play className="w-3.5 h-3.5" />
            {isBenchmarking ? '压测中...' : '运行 64 条对抗基准'}
          </button>
        </header>

        <main className="flex-1 p-4 lg:p-6 max-w-[1360px] w-full mx-auto">
          {globalError && (
            <div
              role="alert"
              className="mb-4 px-4 py-2.5 text-xs font-medium text-red-800 bg-red-50 border border-red-200 rounded-md flex items-center justify-between"
            >
              <span>{globalError}</span>
              <button
                type="button"
                onClick={clearError}
                className="text-red-700 underline ml-4 cursor-pointer"
              >
                关闭
              </button>
            </div>
          )}

          {activeTab === 'console' && (
            <LiveConsoleView
              metrics={metrics}
              traces={traces}
              activeTrace={activeTrace}
              onSelectTrace={setActiveTrace}
              onRunQuery={runQuery}
              onWarmupColdStart={warmupColdStart}
              isQuerying={isQuerying}
              isWarmingUp={isWarmingUp}
            />
          )}

          {activeTab === 'hardening' && (
            <div className="space-y-5">
              <div
                role="tablist"
                aria-label="实测套件切换"
                className="inline-flex flex-wrap bg-white border border-slate-200 rounded-md p-1 gap-1"
              >
                <button
                  type="button"
                  role="tab"
                  aria-selected={verificationSubTab === 'v6-hybrid'}
                  onClick={() => setVerificationSubTab('v6-hybrid')}
                  className={`px-3 py-1.5 text-xs font-medium rounded transition-colors cursor-pointer whitespace-nowrap ${
                    verificationSubTab === 'v6-hybrid'
                      ? 'bg-blue-700 text-white'
                      : 'text-slate-600 hover:text-slate-900 hover:bg-slate-50'
                  }`}
                >
                  v6 混合语义编码（30 题）
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={verificationSubTab === 'v5-concurrency'}
                  onClick={() => setVerificationSubTab('v5-concurrency')}
                  className={`px-3 py-1.5 text-xs font-medium rounded transition-colors cursor-pointer whitespace-nowrap ${
                    verificationSubTab === 'v5-concurrency'
                      ? 'bg-blue-700 text-white'
                      : 'text-slate-600 hover:text-slate-900 hover:bg-slate-50'
                  }`}
                >
                  v5 并发锁解耦
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={verificationSubTab === 'v4-scale'}
                  onClick={() => setVerificationSubTab('v4-scale')}
                  className={`px-3 py-1.5 text-xs font-medium rounded transition-colors cursor-pointer whitespace-nowrap ${
                    verificationSubTab === 'v4-scale'
                      ? 'bg-blue-700 text-white'
                      : 'text-slate-600 hover:text-slate-900 hover:bg-slate-50'
                  }`}
                >
                  v4 嵌套记忆 / HNSW
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={verificationSubTab === 'zero-shot'}
                  onClick={() => setVerificationSubTab('zero-shot')}
                  className={`px-3 py-1.5 text-xs font-medium rounded transition-colors cursor-pointer whitespace-nowrap ${
                    verificationSubTab === 'zero-shot'
                      ? 'bg-blue-700 text-white'
                      : 'text-slate-600 hover:text-slate-900 hover:bg-slate-50'
                  }`}
                >
                  v3 零样本蒸馏
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={verificationSubTab === 'v2-algo'}
                  onClick={() => setVerificationSubTab('v2-algo')}
                  className={`px-3 py-1.5 text-xs font-medium rounded transition-colors cursor-pointer whitespace-nowrap ${
                    verificationSubTab === 'v2-algo'
                      ? 'bg-blue-700 text-white'
                      : 'text-slate-600 hover:text-slate-900 hover:bg-slate-50'
                  }`}
                >
                  v2 高维算法
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={verificationSubTab === 'security-agent'}
                  onClick={() => setVerificationSubTab('security-agent')}
                  className={`px-3 py-1.5 text-xs font-medium rounded transition-colors cursor-pointer whitespace-nowrap ${
                    verificationSubTab === 'security-agent'
                      ? 'bg-blue-700 text-white'
                      : 'text-slate-600 hover:text-slate-900 hover:bg-slate-50'
                  }`}
                >
                  安全与 Agent
                </button>
              </div>

              {verificationSubTab === 'v6-hybrid' && <HybridSemanticV6Panel />}
              {verificationSubTab === 'v5-concurrency' && <ConcurrencyV5Panel />}
              {verificationSubTab === 'v4-scale' && <ScaleMemoryV4Panel />}
              {verificationSubTab === 'zero-shot' && <ZeroShotDistillPanel />}
              {verificationSubTab === 'v2-algo' && <AlgoV2Panel />}
              {verificationSubTab === 'security-agent' && <HardeningAuditPanel />}
            </div>
          )}

          {activeTab === 'benchmark' && (
            <BenchmarkView
              report={benchmarkReport}
              isRunning={isBenchmarking}
              onRunBenchmark={handleBenchmarkTrigger}
            />
          )}

          {activeTab === 'primitives' && (
            <PrimitivesLabView
              metrics={metrics}
              onPersistAction={runPersistAction}
            />
          )}

          {activeTab === 'gateway' && (
            <GatewayConfigView onConfigSaved={refreshState} />
          )}
        </main>
      </div>
    </div>
  );
}
