import { useCallback, useEffect, useState } from 'react';
import {
  Activity,
  BarChart3,
  Clock,
  Database,
  ListTree,
  Moon,
  RefreshCw,
  Sliders,
  Sun,
  Terminal,
  Zap,
} from 'lucide-react';
import { createDemoDatabase, fetchOverview, initDatabaseSchema } from './lib/api';
import { formatBytes } from './lib/format';
import type { OverviewResponse, TimeWindow } from './types';
import { OverviewCockpit } from './components/OverviewCockpit';
import { RequestInspector } from './components/RequestInspector';
import { SqlStudio } from './components/SqlStudio';
import { ModelConfigStudio } from './components/ModelConfigStudio';

type ActiveTab = 'overview' | 'logs' | 'sql' | 'config';

const TIME_WINDOWS: Array<{ id: TimeWindow; label: string }> = [
  { id: '15m', label: '15分钟' },
  { id: 'today', label: '今日' },
  { id: '24h', label: '24小时' },
  { id: '7d', label: '7天' },
  { id: 'all', label: '全部历史' },
];

export default function App() {
  const [tab, setTab] = useState<ActiveTab>('overview');
  const [windowName, setWindowName] = useState<TimeWindow>('all');
  const [selectedDbPath, setSelectedDbPath] = useState<string>('');
  const [overview, setOverview] = useState<OverviewResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [autoRefreshSec, setAutoRefreshSec] = useState<number>(5);
  const [refreshToken, setRefreshToken] = useState<number>(0);
  const [busyAction, setBusyAction] = useState<string | null>(null);
  const [isDark, setIsDark] = useState(true);

  useEffect(() => {
    const html = document.documentElement;
    if (isDark) {
      html.classList.add('dark');
      html.classList.remove('light');
    } else {
      html.classList.remove('dark');
      html.classList.add('light');
    }
  }, [isDark]);

  const loadOverview = useCallback(async () => {
    try {
      setError(null);
      const data = await fetchOverview(windowName, selectedDbPath || undefined);
      setOverview(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  }, [windowName, selectedDbPath]);

  useEffect(() => {
    void loadOverview();
  }, [loadOverview, refreshToken]);

  useEffect(() => {
    if (autoRefreshSec <= 0) return;
    const timer = setInterval(() => {
      setRefreshToken((t) => t + 1);
    }, autoRefreshSec * 1000);
    return () => clearInterval(timer);
  }, [autoRefreshSec]);

  async function handleInitDb() {
    setBusyAction('init');
    try {
      await initDatabaseSchema(selectedDbPath || undefined);
      setRefreshToken((t) => t + 1);
    } finally {
      setBusyAction(null);
    }
  }

  async function handleCreateDemoDb() {
    setBusyAction('demo');
    try {
      const res = await createDemoDatabase();
      if (res.demoPath) {
        setSelectedDbPath(res.demoPath);
      }
      setRefreshToken((t) => t + 1);
    } finally {
      setBusyAction(null);
    }
  }

  const activeDbLabel =
    overview?.databases.find(
      (d) =>
        selectedDbPath
          ? d.path.toLowerCase() === selectedDbPath.toLowerCase()
          : d.isPrimary,
    )?.label || 'edkvm_audit.db';

  return (
    <div className="min-h-screen cockpit-bg relative">
      <div className="pointer-events-none fixed inset-0 cockpit-grid-overlay opacity-70" />

      <div className="relative z-10 max-w-[1560px] mx-auto px-4 sm:px-6 lg:px-8 py-5 space-y-5">
        {/* Top Navigation Glass Header */}
        <header className="glass-card rounded-3xl px-4 sm:px-5 py-3.5 flex flex-col xl:flex-row xl:items-center xl:justify-between gap-3.5 sticky top-3 z-40">
          {/* Left: Brand & Main Tabs */}
          <div className="flex flex-wrap items-center gap-3.5">
            <div className="flex items-center gap-2.5 pr-2">
              <div className="h-9 w-9 rounded-2xl bg-gradient-to-br from-cyan-400 via-emerald-400 to-indigo-500 flex items-center justify-center text-slate-950 shadow-lg shadow-cyan-500/25">
                <Zap className="w-5 h-5 stroke-[2.4]" />
              </div>
              <div>
                <div className="text-sm font-bold tracking-tight flex items-center gap-1.5">
                  <span>ED-KVM Cockpit</span>
                  <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-cyan-500/15 text-cyan-300 border border-cyan-500/25">
                    SQLite 直连
                  </span>
                </div>
                <div className="text-[11px] text-slate-400 font-mono hidden sm:block">
                  解耦式语义缓存可观测控制台
                </div>
              </div>
            </div>

            <nav className="flex flex-wrap items-center gap-1.5 p-1 rounded-2xl bg-slate-500/10 border border-slate-500/15">
              {(
                [
                  ['overview', '总览看板', BarChart3],
                  ['logs', '请求审计流', ListTree],
                  ['sql', 'SQL 自由分析', Terminal],
                  ['config', '模型与参数配置', Sliders],
                ] as const
              ).map(([id, label, Icon]) => (
                <button
                  key={id}
                  onClick={() => setTab(id)}
                  className={`px-3.5 py-2 rounded-xl text-xs font-medium transition cursor-pointer flex items-center gap-1.5 ${
                    tab === id
                      ? 'bg-gradient-to-r from-cyan-500/25 to-emerald-500/20 text-cyan-200 dark:text-cyan-200 border border-cyan-400/35 shadow-sm'
                      : 'text-slate-400 hover:text-slate-200'
                  }`}
                >
                  <Icon className="w-3.5 h-3.5" />
                  <span>{label}</span>
                </button>
              ))}
            </nav>
          </div>

          {/* Right: Time Window + DB Switcher + Refresh + Theme */}
          <div className="flex flex-wrap items-center gap-2">
            {/* Time window pills (relevant for overview & logs) */}
            {(tab === 'overview' || tab === 'logs') && (
              <div className="flex items-center p-1 rounded-2xl bg-slate-500/10 border border-slate-500/15">
                <Clock className="w-3.5 h-3.5 text-slate-400 mx-1.5 hidden sm:block" />
                {TIME_WINDOWS.map((w) => (
                  <button
                    key={w.id}
                    onClick={() => setWindowName(w.id)}
                    className={`px-2.5 py-1.5 rounded-xl text-[11px] font-medium transition cursor-pointer ${
                      windowName === w.id
                        ? 'bg-emerald-500/20 text-emerald-300 border border-emerald-500/30'
                        : 'text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    {w.label}
                  </button>
                ))}
              </div>
            )}

            {/* SQLite File Picker */}
            {overview && overview.databases.length > 0 && (
              <div className="flex items-center gap-1.5 px-2.5 py-1.5 rounded-xl bg-slate-500/10 border border-slate-500/20 text-[11px] font-mono">
                <Database className="w-3.5 h-3.5 text-cyan-400 shrink-0" />
                <select
                  value={selectedDbPath}
                  onChange={(e) => {
                    setSelectedDbPath(e.target.value);
                    setRefreshToken((t) => t + 1);
                  }}
                  title={activeDbLabel}
                  className="bg-transparent focus:outline-none max-w-[200px] cursor-pointer text-xs"
                >
                  <option value="" className="bg-slate-900 text-slate-100">
                    主库 (.env 配置)
                  </option>
                  {overview.databases.map((db) => (
                    <option key={db.path} value={db.path} className="bg-slate-900 text-slate-100">
                      {db.isDemo ? '[沙盒] ' : ''}
                      {db.label} ({db.exists ? formatBytes(db.sizeBytes) : '未创建'})
                    </option>
                  ))}
                </select>
              </div>
            )}

            {/* Auto-refresh */}
            <div className="flex items-center gap-1 px-2.5 py-1.5 rounded-xl bg-slate-500/10 border border-slate-500/20 text-[11px] font-mono">
              <Activity className={`w-3.5 h-3.5 ${autoRefreshSec > 0 ? 'text-emerald-400 animate-pulse' : 'text-slate-400'}`} />
              <select
                value={autoRefreshSec}
                onChange={(e) => setAutoRefreshSec(Number(e.target.value))}
                className="bg-transparent focus:outline-none cursor-pointer text-xs"
              >
                <option value={0} className="bg-slate-900 text-slate-100">手动刷新</option>
                <option value={2} className="bg-slate-900 text-slate-100">2s 轮询</option>
                <option value={5} className="bg-slate-900 text-slate-100">5s 轮询</option>
                <option value={15} className="bg-slate-900 text-slate-100">15s 轮询</option>
              </select>
            </div>

            <button
              onClick={() => setRefreshToken((t) => t + 1)}
              title="立即刷新 SQLite 数据"
              className="p-2 rounded-xl bg-slate-500/10 hover:bg-slate-500/20 border border-slate-500/20 transition cursor-pointer"
            >
              <RefreshCw className={`w-4 h-4 text-cyan-400 ${loading ? 'animate-spin' : ''}`} />
            </button>

            <button
              onClick={() => setIsDark((d) => !d)}
              title={isDark ? '切换到明亮模式' : '切换到赛博深空模式'}
              className="p-2 rounded-xl bg-slate-500/10 hover:bg-slate-500/20 border border-slate-500/20 transition cursor-pointer"
            >
              {isDark ? <Sun className="w-4 h-4 text-amber-300" /> : <Moon className="w-4 h-4 text-slate-700" />}
            </button>
          </div>
        </header>

        {error && (
          <div className="rounded-2xl p-4 bg-rose-500/15 border border-rose-500/30 text-xs text-rose-300 font-mono">
            数据读取异常: {error}
          </div>
        )}

        {/* Active Tab Viewport */}
        <main>
          {tab === 'overview' && overview && (
            <OverviewCockpit
              overview={overview}
              isDark={isDark}
              onInitDb={handleInitDb}
              onCreateDemoDb={handleCreateDemoDb}
              busyAction={busyAction}
            />
          )}

          {tab === 'logs' && (
            <RequestInspector
              windowName={windowName}
              dbPath={selectedDbPath || undefined}
              refreshToken={refreshToken}
            />
          )}

          {tab === 'sql' && <SqlStudio dbPath={selectedDbPath || undefined} />}

          {tab === 'config' && (
            <ModelConfigStudio
              onConfigSaved={() => {
                setRefreshToken((t) => t + 1);
              }}
            />
          )}
        </main>
      </div>
    </div>
  );
}
