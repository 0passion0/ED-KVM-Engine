import React, { useEffect, useState } from 'react';
import { Check, Copy, Save, Send } from 'lucide-react';
import { edkvmApi } from '../api/client';
import type { DecoderMode, EDKVMConfig, EncodingMode, OracleProvider } from '../types/edkvm';

interface GatewayConfigViewProps {
  onConfigSaved: () => Promise<void>;
}

export const GatewayConfigView: React.FC<GatewayConfigViewProps> = ({ onConfigSaved }) => {
  const [config, setConfig] = useState<EDKVMConfig | null>(null);
  const [saving, setSaving] = useState(false);
  const [saveMessage, setSaveMessage] = useState<string | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);
  const [proxyTestOutput, setProxyTestOutput] = useState<string | null>(null);
  const [testingProxy, setTestingProxy] = useState(false);

  const origin =
    typeof window !== 'undefined' ? window.location.origin : 'http://localhost:3000';

  useEffect(() => {
    edkvmApi
      .getConfig()
      .then((data) => setConfig(data))
      .catch((err) => {
        setErrorMessage(err instanceof Error ? err.message : '加载配置失败');
      });
  }, []);

  const curlSnippet = `curl -X POST ${origin}/v1/chat/completions \\
  -H "Content-Type: application/json" \\
  -H "X-EDKVM-Tenant: acme" \\
  -H "X-EDKVM-User: user-01" \\
  -d '{
    "model": "edkvm-manifold-proxy",
    "messages": [{"role": "user", "content": "差旅报销预算 500 元以内，发票齐全，请审批"}]
  }'`;

  const handleCopy = () => {
    void navigator.clipboard?.writeText(curlSnippet);
    setCopied(true);
    setTimeout(() => setCopied(false), 1800);
  };

  const handleTestProxy = async () => {
    setTestingProxy(true);
    setErrorMessage(null);
    try {
      const result = await edkvmApi.testOpenAiProxy('帮我开通 VIP 会员并开启自动续费');
      setProxyTestOutput(
        `HTTP ${result.status} | Route: ${result.routeHeader} | Risk: ${result.riskHeader} | NS: ${result.namespaceHeader ?? 'public::default'} | Guard: ${result.guardHeader ?? 'NONE'} | Writeback: ${result.writebackHeader ?? 'ALLOWED'}\n${JSON.stringify(result.body, null, 2)}`
      );
      await onConfigSaved();
    } catch (err) {
      setErrorMessage(err instanceof Error ? err.message : '代理调用测试失败');
    } finally {
      setTestingProxy(false);
    }
  };

  const handleSave = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!config) return;
    setSaving(true);
    setSaveMessage(null);
    setErrorMessage(null);
    try {
      const updated = await edkvmApi.updateConfig(config);
      setConfig(updated.config);
      setSaveMessage('引擎参数与上游适配器配置已生效。');
      await onConfigSaved();
    } catch (err) {
      setErrorMessage(err instanceof Error ? err.message : '配置保存失败');
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="space-y-6">
      <section className="bg-white border border-slate-200 rounded-lg p-5">
        <div className="flex flex-wrap items-center justify-between gap-3 mb-3">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              OpenAI-Compatible 应用层代理接口（无感接入）
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              任何现有应用仅需将 OpenAI SDK 的 <code className="font-mono">base_url</code> 指向{' '}
              <code className="font-mono text-slate-800">{origin}/v1</code>，即可无缝透明接入 Rust ED-KVM 流形中间件（支持流式 SSE 与非流式）。
            </p>
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={handleCopy}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 bg-slate-50 border border-slate-200 rounded-md hover:bg-slate-100 cursor-pointer whitespace-nowrap"
            >
              {copied ? <Check className="w-3.5 h-3.5 text-emerald-700" /> : <Copy className="w-3.5 h-3.5" />}
              {copied ? '已复制' : '复制 cURL'}
            </button>
            <button
              type="button"
              onClick={() => void handleTestProxy()}
              disabled={testingProxy}
              className="inline-flex items-center gap-1.5 px-3.5 py-1.5 text-xs font-medium text-white bg-blue-700 rounded-md hover:bg-blue-800 disabled:opacity-50 cursor-pointer whitespace-nowrap"
            >
              <Send className="w-3.5 h-3.5" />
              {testingProxy ? '调用中...' : '实时测试 /v1/chat/completions'}
            </button>
          </div>
        </div>

        <pre className="p-3.5 bg-slate-900 text-slate-100 rounded-md text-xs font-mono overflow-x-auto leading-relaxed">
          {curlSnippet}
        </pre>

        {proxyTestOutput && (
          <div className="mt-3">
            <div className="text-xs font-medium text-slate-600 mb-1">
              实时代理响应与 ED-KVM 路由头
            </div>
            <pre className="p-3 bg-slate-50 border border-slate-200 text-slate-800 rounded-md text-[11px] font-mono overflow-x-auto max-h-56 overflow-y-auto">
              {proxyTestOutput}
            </pre>
          </div>
        )}
      </section>

      {config && (
        <form
          onSubmit={handleSave}
          className="bg-white border border-slate-200 rounded-lg p-5 space-y-5"
        >
          <div className="flex items-center justify-between pb-3 border-b border-slate-100">
            <div>
              <h2 className="text-base font-semibold text-slate-900">
                上游神谕适配器、本地解码器与保形风险参数调优
              </h2>
              <p className="text-xs text-slate-500 mt-0.5">
                API 密钥严格由服务端环境变量注入，前端仅选择厂商适配器协议与数学门控参数。
              </p>
            </div>
            <button
              type="submit"
              disabled={saving}
              className="inline-flex items-center gap-1.5 px-4 py-2 text-xs font-medium text-white bg-blue-700 rounded-md hover:bg-blue-800 disabled:opacity-50 cursor-pointer whitespace-nowrap"
            >
              <Save className="w-3.5 h-3.5" />
              {saving ? '保存中...' : '应用配置'}
            </button>
          </div>

          {saveMessage && (
            <div className="text-xs font-medium text-emerald-700">{saveMessage}</div>
          )}
          {errorMessage && (
            <div className="text-xs font-medium text-red-700" role="alert">
              {errorMessage}
            </div>
          )}

          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
            <div>
              <label htmlFor="cfg-oracle" className="block text-xs font-medium text-slate-700 mb-1">
                上游 Oracle 适配器协议
              </label>
              <select
                id="cfg-oracle"
                value={config.oracleProvider}
                onChange={(e) =>
                  setConfig({ ...config, oracleProvider: e.target.value as OracleProvider })
                }
                className="w-full px-3 py-2 text-sm border border-slate-300 rounded-md bg-white focus:outline-none focus:border-blue-600"
              >
                <option value="mock">Deterministic Mock Oracle（零密钥离线）</option>
                <option value="openai">OpenAI-Compatible API（env: OPENAI_API_KEY）</option>
                <option value="gemini">Google Gemini（env: GEMINI_API_KEY）</option>
                <option value="anthropic">Anthropic Messages（env: ANTHROPIC_API_KEY）</option>
              </select>
            </div>

            <div>
              <label htmlFor="cfg-decoder" className="block text-xs font-medium text-slate-700 mb-1">
                本地轻量解码器模式
              </label>
              <select
                id="cfg-decoder"
                value={config.decoderMode}
                onChange={(e) =>
                  setConfig({ ...config, decoderMode: e.target.value as DecoderMode })
                }
                className="w-full px-3 py-2 text-sm border border-slate-300 rounded-md bg-white focus:outline-none focus:border-blue-600"
              >
                <option value="skeleton">双轨制参数化骨架合成器（&lt;1ms 回退）</option>
                <option value="local_slm">本地 1B–3B 小模型 API（Ollama / vLLM）</option>
              </select>
            </div>

            <div>
              <label htmlFor="cfg-alpha" className="block text-xs font-medium text-slate-700 mb-1">
                最大允许智力损耗 α（默认 0.06 ⇒ ≥94%）
              </label>
              <input
                id="cfg-alpha"
                type="number"
                step="0.01"
                min="0.01"
                max="0.25"
                value={config.alpha}
                onChange={(e) => setConfig({ ...config, alpha: Number(e.target.value) })}
                className="w-full px-3 py-2 text-sm font-mono tabular-nums border border-slate-300 rounded-md focus:outline-none focus:border-blue-600"
              />
            </div>

            <div>
              <label htmlFor="cfg-surg" className="block text-xs font-medium text-slate-700 mb-1">
                外科手术穿透倍率 κ（λ_surg = κ·λ_t）
              </label>
              <input
                id="cfg-surg"
                type="number"
                step="0.1"
                min="1.1"
                max="5.0"
                value={config.surgRatio}
                onChange={(e) => setConfig({ ...config, surgRatio: Number(e.target.value) })}
                className="w-full px-3 py-2 text-sm font-mono tabular-nums border border-slate-300 rounded-md focus:outline-none focus:border-blue-600"
              />
            </div>

            <div>
              <label htmlFor="cfg-audit" className="block text-xs font-medium text-slate-700 mb-1">
                影子盲测抽样率 p_audit
              </label>
              <input
                id="cfg-audit"
                type="number"
                step="0.01"
                min="0.0"
                max="1.0"
                value={config.auditProb}
                onChange={(e) => setConfig({ ...config, auditProb: Number(e.target.value) })}
                className="w-full px-3 py-2 text-sm font-mono tabular-nums border border-slate-300 rounded-md focus:outline-none focus:border-blue-600"
              />
            </div>

            <div>
              <label htmlFor="cfg-edge-thresh" className="block text-xs font-medium text-slate-700 mb-1">
                单边裂缝能量阈值 τ_edge
              </label>
              <input
                id="cfg-edge-thresh"
                type="number"
                step="0.02"
                min="0.02"
                max="2.0"
                value={config.edgeThresh}
                onChange={(e) => setConfig({ ...config, edgeThresh: Number(e.target.value) })}
                className="w-full px-3 py-2 text-sm font-mono tabular-nums border border-slate-300 rounded-md focus:outline-none focus:border-blue-600"
              />
            </div>
          </div>

          <div className="pt-4 border-t border-slate-100">
            <div className="text-xs font-semibold text-slate-800 mb-2.5">
              v6 语义编码流形与可选外部 Embedding 适配器（无锁预取）
            </div>
            <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
              <div>
                <label htmlFor="cfg-encoding-mode" className="block text-xs font-medium text-slate-700 mb-1">
                  语义编码模式
                </label>
                <select
                  id="cfg-encoding-mode"
                  value={config.encodingMode ?? 'hybrid_dense_symbolic'}
                  onChange={(e) =>
                    setConfig({ ...config, encodingMode: e.target.value as EncodingMode })
                  }
                  className="w-full px-3 py-2 text-sm border border-slate-300 rounded-md bg-white focus:outline-none focus:border-blue-600"
                >
                  <option value="hybrid_dense_symbolic">
                    v6 混合稠密向量 + 复数符号（推荐）
                  </option>
                  <option value="char_rff">v3 字符级 RFF + 复数符号（基线）</option>
                </select>
              </div>

              <div>
                <label htmlFor="cfg-embed-url" className="block text-xs font-medium text-slate-700 mb-1">
                  外部 Embedding Base URL（留空走本地亚毫秒编码）
                </label>
                <input
                  id="cfg-embed-url"
                  type="text"
                  placeholder="http://localhost:11434/v1 或留空"
                  value={config.embeddingBaseUrl ?? ''}
                  onChange={(e) => setConfig({ ...config, embeddingBaseUrl: e.target.value })}
                  className="w-full px-3 py-2 text-sm font-mono border border-slate-300 rounded-md focus:outline-none focus:border-blue-600"
                />
              </div>

              <div>
                <label htmlFor="cfg-embed-model" className="block text-xs font-medium text-slate-700 mb-1">
                  外部 Embedding 模型名（可选，密钥走 EMBEDDING_API_KEY）
                </label>
                <input
                  id="cfg-embed-model"
                  type="text"
                  placeholder="bge-m3 / text-embedding-3-small"
                  value={config.embeddingModel ?? ''}
                  onChange={(e) => setConfig({ ...config, embeddingModel: e.target.value })}
                  className="w-full px-3 py-2 text-sm font-mono border border-slate-300 rounded-md focus:outline-none focus:border-blue-600"
                />
              </div>
            </div>
          </div>

          <div className="pt-4 border-t border-slate-100">
            <div className="text-xs font-semibold text-slate-800 mb-2.5">
              生产安全隔离与 Agent 工具链直通策略
            </div>
            <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
              <label className="flex items-start gap-2.5 p-3 border border-slate-200 rounded-md bg-slate-50/50 cursor-pointer">
                <input
                  type="checkbox"
                  checked={config.strictTenantIsolation}
                  onChange={(e) =>
                    setConfig({ ...config, strictTenantIsolation: e.target.checked })
                  }
                  className="mt-0.5 rounded border-slate-300 text-blue-700 focus:ring-blue-600"
                />
                <div>
                  <div className="text-xs font-medium text-slate-900">多租户/用户严格隔离</div>
                  <div className="text-[11px] text-slate-500 mt-0.5">
                    按 tenant::user::sys_hash 强隔离骨架库，阻断跨用户串话
                  </div>
                </div>
              </label>

              <label className="flex items-start gap-2.5 p-3 border border-slate-200 rounded-md bg-slate-50/50 cursor-pointer">
                <input
                  type="checkbox"
                  checked={config.enablePiiGuard}
                  onChange={(e) => setConfig({ ...config, enablePiiGuard: e.target.checked })}
                  className="mt-0.5 rounded border-slate-300 text-blue-700 focus:ring-blue-600"
                />
                <div>
                  <div className="text-xs font-medium text-slate-900">双向 PII / 密钥防线</div>
                  <div className="text-[11px] text-slate-500 mt-0.5">
                    含密码、API Key、JWT、手机号/证件号的请求与响应禁止入库
                  </div>
                </div>
              </label>

              <label className="flex items-start gap-2.5 p-3 border border-slate-200 rounded-md bg-slate-50/50 cursor-pointer">
                <input
                  type="checkbox"
                  checked={config.bypassVolatileIntents}
                  onChange={(e) =>
                    setConfig({ ...config, bypassVolatileIntents: e.target.checked })
                  }
                  className="mt-0.5 rounded border-slate-300 text-blue-700 focus:ring-blue-600"
                />
                <div>
                  <div className="text-xs font-medium text-slate-900">实时态与副作用直通</div>
                  <div className="text-[11px] text-slate-500 mt-0.5">
                    实时余额、天气、订单查询及写入操作自动穿透并跳过缓存写回
                  </div>
                </div>
              </label>
            </div>
          </div>
        </form>
      )}
    </div>
  );
};
