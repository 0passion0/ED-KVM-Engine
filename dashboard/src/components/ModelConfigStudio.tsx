import { useEffect, useState } from 'react';
import {
  Activity,
  CheckCircle2,
  Cpu,
  Database,
  Eye,
  EyeOff,
  Globe,
  HardDrive,
  RefreshCw,
  Save,
  Server,
  ShieldCheck,
  Sliders,
  XCircle,
} from 'lucide-react';
import { fetchConfig, probeEndpoints, saveConfig } from '../lib/api';
import type { ProbeResponse } from '../types';

interface ModelConfigStudioProps {
  onConfigSaved?: () => void;
}

export function ModelConfigStudio({ onConfigSaved }: ModelConfigStudioProps) {
  const [values, setValues] = useState<Record<string, string>>({});
  const [envPath, setEnvPath] = useState('');
  const [hasDotEnv, setHasDotEnv] = useState(false);
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [probing, setProbing] = useState(false);
  const [probe, setProbe] = useState<ProbeResponse | null>(null);
  const [message, setMessage] = useState<{ type: 'ok' | 'err'; text: string } | null>(null);
  const [revealSecrets, setRevealSecrets] = useState(false);

  async function loadAll() {
    setLoading(true);
    try {
      const cfg = await fetchConfig();
      setValues(cfg.values);
      setEnvPath(cfg.envPath);
      setHasDotEnv(cfg.hasDotEnv);
    } catch (err) {
      setMessage({ type: 'err', text: err instanceof Error ? err.message : String(err) });
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    void loadAll();
  }, []);

  function updateField(key: string, val: string) {
    setValues((prev) => ({ ...prev, [key]: val }));
  }

  function applyLocalDefaultPreset() {
    setValues((prev) => ({
      ...prev,
      EDKVM_AUTO_START_MODELS: 'true',
      EMBEDDING_BASE_URL: 'http://127.0.0.1:18090/v1',
      EMBEDDING_MODEL: 'BAAI/bge-m3',
      EDKVM_EMBED_MODEL_ID: 'bge-m3-1024',
      EDKVM_EMBED_VECTOR_DIM: '1024',
      EDKVM_HNSW_STORAGE_FP16: 'true',
      RERANKER_BASE_URL: 'http://127.0.0.1:18091',
      RERANKER_MODEL: 'BAAI/bge-reranker-v2-m3',
      RERANKER_MODE: 'ce_only',
      EDKVM_RERANKER_BIDIRECTIONAL: 'true',
      EDKVM_ENABLE_L2_SHARING: 'true',
      EDKVM_ENABLE_DAG_PARTIAL_HIT: 'true',
      EDKVM_ENABLE_SEMANTIC_SINGLEFLIGHT: 'true',
      EDKVM_ENABLE_COST_AWARE_ROI_GATE: 'true',
      EDKVM_ENABLE_COUNTERFACTUAL_NEAR_MISS_AUDIT: 'true',
    }));
    setMessage({
      type: 'ok',
      text: '已应用「本地默认最强模式」预设 (BAAI/bge-m3 + BAAI/bge-reranker-v2-m3)，点击右上角「保存到 .env」生效。',
    });
  }

  function applyRemoteClusterPreset() {
    setValues((prev) => ({
      ...prev,
      EDKVM_AUTO_START_MODELS: 'false',
      EMBEDDING_BASE_URL:
        prev.EMBEDDING_BASE_URL?.includes('127.0.0.1') ? 'https://your-gpu-cluster.example.com/v1' : prev.EMBEDDING_BASE_URL,
      RERANKER_BASE_URL:
        prev.RERANKER_BASE_URL?.includes('127.0.0.1') ? 'https://your-gpu-cluster.example.com/rerank' : prev.RERANKER_BASE_URL,
    }));
    setMessage({
      type: 'ok',
      text: '已切换为「远程模型集群模式」(已关闭本地自动拉起)，请填入远程 Embedding / Reranker URL 后保存。',
    });
  }

  async function handleSave() {
    setSaving(true);
    setMessage(null);
    try {
      const res = await saveConfig(values);
      setValues(res.values);
      setHasDotEnv(res.hasDotEnv);
      setMessage({
        type: 'ok',
        text: `配置已写入 ${res.envPath}。如 Rust 网关正在运行，重启 edkvm-server 即可载入最新模型参数。`,
      });
      onConfigSaved?.();
    } catch (err) {
      setMessage({ type: 'err', text: err instanceof Error ? err.message : String(err) });
    } finally {
      setSaving(false);
    }
  }

  async function handleProbe() {
    setProbing(true);
    try {
      const res = await probeEndpoints({
        embeddingBaseUrl: values.EMBEDDING_BASE_URL,
        rerankerBaseUrl: values.RERANKER_BASE_URL,
        backendAddr: values.EDKVM_BACKEND_ADDR,
      });
      setProbe(res);
    } catch (err) {
      setMessage({ type: 'err', text: err instanceof Error ? err.message : String(err) });
    } finally {
      setProbing(false);
    }
  }

  if (loading) {
    return <div className="glass-card rounded-3xl p-8 text-center text-sm text-slate-400">正在加载配置...</div>;
  }

  const toggleKeys = [
    ['EDKVM_AUTO_START_MODELS', '本地模型随网关自动启动 (bge-m3 + bge-reranker-v2-m3)'],
    ['EDKVM_ENABLE_L2_SHARING', '启用 L2 全局跨租户语义共享缓存'],
    ['EDKVM_ENABLE_DAG_PARTIAL_HIT', '启用 DAG 节点局部命中 + Path-B 锚点补全'],
    ['EDKVM_ENABLE_SEMANTIC_SINGLEFLIGHT', '启用同义语义 Singleflight 请求合并'],
    ['EDKVM_ENABLE_COST_AWARE_ROI_GATE', '启用 VoI 成本感知动态精排门控'],
    ['EDKVM_ENABLE_COUNTERFACTUAL_NEAR_MISS_AUDIT', '启用反事实 Near-Miss 审计校正'],
    ['EDKVM_RERANKER_BIDIRECTIONAL', '启用双向对称 Cross-Encoder 校验'],
    ['EDKVM_HNSW_STORAGE_FP16', 'HNSW 向量索引启用 FP16 量化压缩'],
  ] as const;

  return (
    <div className="space-y-5">
      {/* Header Controls */}
      <div className="glass-card rounded-3xl p-5 flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4">
        <div>
          <div className="flex items-center gap-2">
            <Sliders className="w-4 h-4 text-cyan-400" />
            <h2 className="text-sm font-semibold">模型调度与引擎参数配置中心</h2>
            <span className="text-[11px] font-mono px-2 py-0.5 rounded bg-slate-500/15 text-slate-300">
              {hasDotEnv ? '.env 已存在' : '首次保存将创建 .env'}
            </span>
          </div>
          <p className="text-xs font-mono text-slate-400 mt-1">{envPath}</p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <button
            onClick={applyLocalDefaultPreset}
            className="px-3 py-2 rounded-xl text-xs bg-emerald-500/15 hover:bg-emerald-500/25 text-emerald-300 border border-emerald-500/30 transition cursor-pointer flex items-center gap-1.5"
          >
            <HardDrive className="w-3.5 h-3.5" />
            本地默认 (bge-m3 + reranker)
          </button>
          <button
            onClick={applyRemoteClusterPreset}
            className="px-3 py-2 rounded-xl text-xs bg-violet-500/15 hover:bg-violet-500/25 text-violet-300 border border-violet-500/30 transition cursor-pointer flex items-center gap-1.5"
          >
            <Globe className="w-3.5 h-3.5" />
            远程 GPU 集群预设
          </button>
          <button
            onClick={handleProbe}
            disabled={probing}
            className="px-3 py-2 rounded-xl text-xs bg-slate-500/15 hover:bg-slate-500/25 border border-slate-500/25 transition cursor-pointer flex items-center gap-1.5 disabled:opacity-50"
          >
            <Activity className={`w-3.5 h-3.5 ${probing ? 'animate-spin' : 'text-cyan-400'}`} />
            {probing ? '探测中...' : '实时连通性测试'}
          </button>
          <button
            onClick={handleSave}
            disabled={saving}
            className="px-4 py-2 rounded-xl text-xs font-semibold bg-gradient-to-r from-cyan-500 to-emerald-500 text-slate-950 hover:brightness-110 shadow-lg shadow-cyan-500/20 transition cursor-pointer flex items-center gap-1.5 disabled:opacity-50"
          >
            <Save className="w-3.5 h-3.5" />
            {saving ? '写入 .env...' : '保存到 .env'}
          </button>
        </div>
      </div>

      {message && (
        <div
          className={`rounded-2xl p-3.5 text-xs border flex items-center gap-2 ${
            message.type === 'ok'
              ? 'bg-emerald-500/15 border-emerald-500/30 text-emerald-300'
              : 'bg-rose-500/15 border-rose-500/30 text-rose-300'
          }`}
        >
          {message.type === 'ok' ? <CheckCircle2 className="w-4 h-4 shrink-0" /> : <XCircle className="w-4 h-4 shrink-0" />}
          <span>{message.text}</span>
        </div>
      )}

      {/* Probe Result Cards */}
      {probe && (
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          {[probe.embedding, probe.reranker, probe.backend].map((item) => (
            <div
              key={item.name}
              className={`glass-card rounded-2xl p-4 border ${
                item.ok ? 'border-emerald-500/35' : 'border-rose-500/30'
              }`}
            >
              <div className="flex items-center justify-between">
                <span className="text-xs font-semibold">{item.name}</span>
                <span
                  className={`px-2 py-0.5 rounded-full text-[10px] font-mono font-semibold ${
                    item.ok ? 'bg-emerald-500/15 text-emerald-400' : 'bg-rose-500/15 text-rose-400'
                  }`}
                >
                  {item.ok ? `ONLINE · ${item.latencyMs}ms` : 'OFFLINE'}
                </span>
              </div>
              <div className="text-[11px] font-mono text-slate-400 mt-1.5 truncate" title={item.url}>
                {item.url}
              </div>
              <div className="text-[11px] font-mono text-slate-500 mt-1 truncate" title={item.detail}>
                {item.detail}
              </div>
            </div>
          ))}
        </div>
      )}

      {/* Main Model Configuration Cards */}
      <div className="grid grid-cols-1 xl:grid-cols-2 gap-5">
        {/* Embedding Config */}
        <section className="glass-card rounded-3xl p-5 space-y-4">
          <div className="flex items-center justify-between border-b border-slate-500/15 pb-3">
            <div className="flex items-center gap-2">
              <Cpu className="w-4 h-4 text-cyan-400" />
              <h3 className="text-sm font-semibold">Embedding 语义向量模型 (默认 BAAI/bge-m3)</h3>
            </div>
            <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-cyan-500/15 text-cyan-300">
              必须启动后可用
            </span>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3.5 text-xs">
            <div className="sm:col-span-2">
              <label className="block text-slate-400 mb-1">EMBEDDING_BASE_URL（本地默认 :18090，可改远程地址）</label>
              <input
                value={values.EMBEDDING_BASE_URL || ''}
                onChange={(e) => updateField('EMBEDDING_BASE_URL', e.target.value)}
                className="w-full px-3 py-2 rounded-xl font-mono bg-slate-500/10 border border-slate-500/20 focus:border-cyan-400/60 focus:outline-none"
              />
            </div>
            <div>
              <label className="block text-slate-400 mb-1">EMBEDDING_MODEL</label>
              <input
                value={values.EMBEDDING_MODEL || ''}
                onChange={(e) => updateField('EMBEDDING_MODEL', e.target.value)}
                className="w-full px-3 py-2 rounded-xl font-mono bg-slate-500/10 border border-slate-500/20 focus:outline-none"
              />
            </div>
            <div>
              <label className="block text-slate-400 mb-1">EDKVM_EMBED_MODEL_ID / 命名空间版本</label>
              <input
                value={values.EDKVM_EMBED_MODEL_ID || ''}
                onChange={(e) => updateField('EDKVM_EMBED_MODEL_ID', e.target.value)}
                className="w-full px-3 py-2 rounded-xl font-mono bg-slate-500/10 border border-slate-500/20 focus:outline-none"
              />
            </div>
            <div>
              <label className="block text-slate-400 mb-1">EDKVM_EMBED_VECTOR_DIM (向量维度)</label>
              <input
                value={values.EDKVM_EMBED_VECTOR_DIM || ''}
                onChange={(e) => updateField('EDKVM_EMBED_VECTOR_DIM', e.target.value)}
                className="w-full px-3 py-2 rounded-xl font-mono bg-slate-500/10 border border-slate-500/20 focus:outline-none"
              />
            </div>
            <div>
              <label className="block text-slate-400 mb-1">EMBEDDING_API_KEY (远程服务选填)</label>
              <input
                type={revealSecrets ? 'text' : 'password'}
                value={values.EMBEDDING_API_KEY || ''}
                onChange={(e) => updateField('EMBEDDING_API_KEY', e.target.value)}
                placeholder="本地模式可留空"
                className="w-full px-3 py-2 rounded-xl font-mono bg-slate-500/10 border border-slate-500/20 focus:outline-none"
              />
            </div>
          </div>
        </section>

        {/* Reranker Config */}
        <section className="glass-card rounded-3xl p-5 space-y-4">
          <div className="flex items-center justify-between border-b border-slate-500/15 pb-3">
            <div className="flex items-center gap-2">
              <ShieldCheck className="w-4 h-4 text-emerald-400" />
              <h3 className="text-sm font-semibold">Reranker 精排模型 (默认 BAAI/bge-reranker-v2-m3)</h3>
            </div>
            <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-emerald-500/15 text-emerald-300">
              必须启动后可用
            </span>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3.5 text-xs">
            <div className="sm:col-span-2">
              <label className="block text-slate-400 mb-1">RERANKER_BASE_URL（本地默认 :18091，可改远程地址）</label>
              <input
                value={values.RERANKER_BASE_URL || ''}
                onChange={(e) => updateField('RERANKER_BASE_URL', e.target.value)}
                className="w-full px-3 py-2 rounded-xl font-mono bg-slate-500/10 border border-slate-500/20 focus:border-cyan-400/60 focus:outline-none"
              />
            </div>
            <div>
              <label className="block text-slate-400 mb-1">RERANKER_MODEL</label>
              <input
                value={values.RERANKER_MODEL || ''}
                onChange={(e) => updateField('RERANKER_MODEL', e.target.value)}
                className="w-full px-3 py-2 rounded-xl font-mono bg-slate-500/10 border border-slate-500/20 focus:outline-none"
              />
            </div>
            <div>
              <label className="block text-slate-400 mb-1">RERANKER_MODE</label>
              <select
                value={values.RERANKER_MODE || 'ce_only'}
                onChange={(e) => updateField('RERANKER_MODE', e.target.value)}
                className="w-full px-3 py-2 rounded-xl font-mono bg-slate-900/80 border border-slate-500/20 focus:outline-none"
              >
                <option value="ce_only">ce_only (默认 bge-reranker-v2-m3)</option>
                <option value="cascade_dual">cascade_dual (CE + NLI 双阶段)</option>
                <option value="nli_only">nli_only (仅 DeBERTa NLI)</option>
              </select>
            </div>
            <div>
              <label className="block text-slate-400 mb-1">灰区区间 GREY_LOW / GREY_HIGH</label>
              <div className="grid grid-cols-2 gap-2">
                <input
                  value={values.EDKVM_RERANKER_GREY_LOW || ''}
                  onChange={(e) => updateField('EDKVM_RERANKER_GREY_LOW', e.target.value)}
                  className="px-2.5 py-2 rounded-xl font-mono bg-slate-500/10 border border-slate-500/20 focus:outline-none"
                />
                <input
                  value={values.EDKVM_RERANKER_GREY_HIGH || ''}
                  onChange={(e) => updateField('EDKVM_RERANKER_GREY_HIGH', e.target.value)}
                  className="px-2.5 py-2 rounded-xl font-mono bg-slate-500/10 border border-slate-500/20 focus:outline-none"
                />
              </div>
            </div>
            <div>
              <label className="block text-slate-400 mb-1">超时 (ms) / Top-K</label>
              <div className="grid grid-cols-2 gap-2">
                <input
                  value={values.EDKVM_RERANKER_TIMEOUT_MS || ''}
                  onChange={(e) => updateField('EDKVM_RERANKER_TIMEOUT_MS', e.target.value)}
                  className="px-2.5 py-2 rounded-xl font-mono bg-slate-500/10 border border-slate-500/20 focus:outline-none"
                />
                <input
                  value={values.EDKVM_RERANKER_TOP_K || ''}
                  onChange={(e) => updateField('EDKVM_RERANKER_TOP_K', e.target.value)}
                  className="px-2.5 py-2 rounded-xl font-mono bg-slate-500/10 border border-slate-500/20 focus:outline-none"
                />
              </div>
            </div>
          </div>
        </section>

        {/* Upstream Oracle LLM Config */}
        <section className="glass-card rounded-3xl p-5 space-y-4">
          <div className="flex items-center justify-between border-b border-slate-500/15 pb-3">
            <div className="flex items-center gap-2">
              <Server className="w-4 h-4 text-indigo-400" />
              <h3 className="text-sm font-semibold">上游大模型 Oracle 与本地解码器</h3>
            </div>
            <button
              onClick={() => setRevealSecrets((v) => !v)}
              className="text-xs text-slate-400 hover:text-slate-200 flex items-center gap-1 cursor-pointer"
            >
              {revealSecrets ? <EyeOff className="w-3.5 h-3.5" /> : <Eye className="w-3.5 h-3.5" />}
              {revealSecrets ? '隐藏密钥' : '显示密钥'}
            </button>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3.5 text-xs">
            <div>
              <label className="block text-slate-400 mb-1">EDKVM_ORACLE_PROVIDER</label>
              <select
                value={values.EDKVM_ORACLE_PROVIDER || ''}
                onChange={(e) => updateField('EDKVM_ORACLE_PROVIDER', e.target.value)}
                className="w-full px-3 py-2 rounded-xl font-mono bg-slate-900/80 border border-slate-500/20 focus:outline-none"
              >
                <option value="">自动推断 (根据已配置 API Key)</option>
                <option value="openai">openai</option>
                <option value="gemini">gemini</option>
                <option value="anthropic">anthropic</option>
                <option value="mock">mock (离线测试)</option>
              </select>
            </div>
            <div>
              <label className="block text-slate-400 mb-1">EDKVM_BACKEND_ADDR</label>
              <input
                value={values.EDKVM_BACKEND_ADDR || ''}
                onChange={(e) => updateField('EDKVM_BACKEND_ADDR', e.target.value)}
                className="w-full px-3 py-2 rounded-xl font-mono bg-slate-500/10 border border-slate-500/20 focus:outline-none"
              />
            </div>
            <div>
              <label className="block text-slate-400 mb-1">OPENAI_BASE_URL</label>
              <input
                value={values.OPENAI_BASE_URL || ''}
                onChange={(e) => updateField('OPENAI_BASE_URL', e.target.value)}
                className="w-full px-3 py-2 rounded-xl font-mono bg-slate-500/10 border border-slate-500/20 focus:outline-none"
              />
            </div>
            <div>
              <label className="block text-slate-400 mb-1">OPENAI_MODEL</label>
              <input
                value={values.OPENAI_MODEL || ''}
                onChange={(e) => updateField('OPENAI_MODEL', e.target.value)}
                className="w-full px-3 py-2 rounded-xl font-mono bg-slate-500/10 border border-slate-500/20 focus:outline-none"
              />
            </div>
            <div>
              <label className="block text-slate-400 mb-1">OPENAI_API_KEY</label>
              <input
                type={revealSecrets ? 'text' : 'password'}
                value={values.OPENAI_API_KEY || ''}
                onChange={(e) => updateField('OPENAI_API_KEY', e.target.value)}
                className="w-full px-3 py-2 rounded-xl font-mono bg-slate-500/10 border border-slate-500/20 focus:outline-none"
              />
            </div>
            <div>
              <label className="block text-slate-400 mb-1">GEMINI_API_KEY</label>
              <input
                type={revealSecrets ? 'text' : 'password'}
                value={values.GEMINI_API_KEY || ''}
                onChange={(e) => updateField('GEMINI_API_KEY', e.target.value)}
                className="w-full px-3 py-2 rounded-xl font-mono bg-slate-500/10 border border-slate-500/20 focus:outline-none"
              />
            </div>
            <div>
              <label className="block text-slate-400 mb-1">LOCAL_DECODER_BASE_URL (Ollama/vLLM)</label>
              <input
                value={values.LOCAL_DECODER_BASE_URL || ''}
                onChange={(e) => updateField('LOCAL_DECODER_BASE_URL', e.target.value)}
                placeholder="http://127.0.0.1:11434/v1"
                className="w-full px-3 py-2 rounded-xl font-mono bg-slate-500/10 border border-slate-500/20 focus:outline-none"
              />
            </div>
            <div>
              <label className="block text-slate-400 mb-1">LOCAL_DECODER_MODEL</label>
              <input
                value={values.LOCAL_DECODER_MODEL || ''}
                onChange={(e) => updateField('LOCAL_DECODER_MODEL', e.target.value)}
                className="w-full px-3 py-2 rounded-xl font-mono bg-slate-500/10 border border-slate-500/20 focus:outline-none"
              />
            </div>
          </div>
        </section>

        {/* Strongest Mode & SQLite Storage */}
        <section className="glass-card rounded-3xl p-5 space-y-4">
          <div className="flex items-center justify-between border-b border-slate-500/15 pb-3">
            <div className="flex items-center gap-2">
              <Database className="w-4 h-4 text-amber-400" />
              <h3 className="text-sm font-semibold">最强模式内核开关、阈值与 SQLite 路径</h3>
            </div>
            <button
              onClick={loadAll}
              className="text-xs text-slate-400 hover:text-slate-200 flex items-center gap-1 cursor-pointer"
            >
              <RefreshCw className="w-3.5 h-3.5" /> 重新读取
            </button>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
            {toggleKeys.map(([key, label]) => {
              const checked = String(values[key] || '').toLowerCase() === 'true';
              return (
                <label
                  key={key}
                  className="flex items-center justify-between gap-2 rounded-xl px-3 py-2 bg-slate-500/10 border border-slate-500/15 cursor-pointer hover:border-cyan-400/35 transition"
                >
                  <span className="text-[11px] leading-tight">{label}</span>
                  <input
                    type="checkbox"
                    checked={checked}
                    onChange={(e) => updateField(key, e.target.checked ? 'true' : 'false')}
                    className="h-4 w-4 accent-cyan-400 shrink-0"
                  />
                </label>
              );
            })}
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 text-xs pt-1">
            <div>
              <label className="block text-slate-400 mb-1">L2 相似度阈值</label>
              <input
                value={values.EDKVM_L2_SIMILARITY_THRESHOLD || ''}
                onChange={(e) => updateField('EDKVM_L2_SIMILARITY_THRESHOLD', e.target.value)}
                className="w-full px-3 py-2 rounded-xl font-mono bg-slate-500/10 border border-slate-500/20 focus:outline-none"
              />
            </div>
            <div>
              <label className="block text-slate-400 mb-1">CRC 风险门限</label>
              <input
                value={values.EDKVM_CRC_RISK_THRESHOLD || ''}
                onChange={(e) => updateField('EDKVM_CRC_RISK_THRESHOLD', e.target.value)}
                className="w-full px-3 py-2 rounded-xl font-mono bg-slate-500/10 border border-slate-500/20 focus:outline-none"
              />
            </div>
            <div>
              <label className="block text-slate-400 mb-1">快速直通风险上限</label>
              <input
                value={values.EDKVM_CRC_FAST_RISK_THRESHOLD || ''}
                onChange={(e) => updateField('EDKVM_CRC_FAST_RISK_THRESHOLD', e.target.value)}
                className="w-full px-3 py-2 rounded-xl font-mono bg-slate-500/10 border border-slate-500/20 focus:outline-none"
              />
            </div>
            <div className="sm:col-span-2">
              <label className="block text-slate-400 mb-1">EDKVM_SQLITE_PATH</label>
              <input
                value={values.EDKVM_SQLITE_PATH || ''}
                onChange={(e) => updateField('EDKVM_SQLITE_PATH', e.target.value)}
                className="w-full px-3 py-2 rounded-xl font-mono bg-slate-500/10 border border-slate-500/20 focus:outline-none"
              />
            </div>
            <div>
              <label className="block text-slate-400 mb-1">输入/输出单价 ($/1M)</label>
              <div className="grid grid-cols-2 gap-1.5">
                <input
                  value={values.EDKVM_INPUT_PRICE_PER_1M || ''}
                  onChange={(e) => updateField('EDKVM_INPUT_PRICE_PER_1M', e.target.value)}
                  className="px-2 py-2 rounded-xl font-mono bg-slate-500/10 border border-slate-500/20 focus:outline-none"
                />
                <input
                  value={values.EDKVM_OUTPUT_PRICE_PER_1M || ''}
                  onChange={(e) => updateField('EDKVM_OUTPUT_PRICE_PER_1M', e.target.value)}
                  className="px-2 py-2 rounded-xl font-mono bg-slate-500/10 border border-slate-500/20 focus:outline-none"
                />
              </div>
            </div>
          </div>
        </section>
      </div>
    </div>
  );
}
