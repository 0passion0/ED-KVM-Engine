import React, { useEffect, useState } from 'react';
import { GitCompare, HardDrive, RefreshCw, Trash2 } from 'lucide-react';
import { edkvmApi } from '../api/client';
import type { AnalogyDiagnostics, EDKVMMetrics, PersistAction } from '../types/edkvm';

interface PrimitivesLabViewProps {
  metrics: EDKVMMetrics | null;
  onPersistAction: (action: PersistAction) => Promise<string>;
}

export const PrimitivesLabView: React.FC<PrimitivesLabViewProps> = ({
  metrics,
  onPersistAction,
}) => {
  const [queryA, setQueryA] = useState('帮我开通企业版 VIP 会员，并开启自动续费');
  const [queryB, setQueryB] = useState('帮我取消企业版 VIP 会员，并关闭自动续费');
  const [diag, setDiag] = useState<AnalogyDiagnostics | null>(null);
  const [isComparing, setIsComparing] = useState(false);
  const [persistNotice, setPersistNotice] = useState<string | null>(null);
  const [isPersisting, setIsPersisting] = useState(false);

  const runCompare = async (a = queryA, b = queryB) => {
    if (!a.trim() || !b.trim()) return;
    setIsComparing(true);
    try {
      const data = await edkvmApi.runAnalogyDiagnostics(a, b);
      setDiag(data);
    } finally {
      setIsComparing(false);
    }
  };

  useEffect(() => {
    void runCompare();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const handlePersist = async (action: PersistAction) => {
    setIsPersisting(true);
    try {
      const msg = await onPersistAction(action);
      setPersistNotice(msg);
    } finally {
      setIsPersisting(false);
    }
  };

  return (
    <div className="space-y-6">
      <section className="bg-white border border-slate-200 rounded-lg p-5">
        <div className="flex flex-wrap items-center justify-between gap-2 mb-4">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              原语 1：FHRR 复单位环面极性正交性与算子级类比迁移验证
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              对比扁平余弦相似度与 FHRR 环面相似度 sim_T(h_A, h_B)，实时验证否定算子 N 如何消除语义碰撞。
            </p>
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => {
                const a = '差旅报销预算 500 元以内，发票齐全，请审批';
                const b = '差旅报销预算 500 元以上，发票齐全，请审批';
                setQueryA(a);
                setQueryB(b);
                void runCompare(a, b);
              }}
              className="px-3 py-1.5 text-xs font-medium text-slate-700 bg-slate-50 border border-slate-200 rounded-md hover:bg-slate-100 whitespace-nowrap cursor-pointer"
            >
              测试数值边界翻转
            </button>
            <button
              type="button"
              onClick={() => {
                const a = '帮我开通企业版 VIP 会员，并开启自动续费';
                const b = '帮我取消企业版 VIP 会员，并关闭自动续费';
                setQueryA(a);
                setQueryB(b);
                void runCompare(a, b);
              }}
              className="px-3 py-1.5 text-xs font-medium text-slate-700 bg-slate-50 border border-slate-200 rounded-md hover:bg-slate-100 whitespace-nowrap cursor-pointer"
            >
              测试否定词翻转
            </button>
          </div>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          <div>
            <label htmlFor="fhrr-query-a" className="block text-xs font-medium text-slate-700 mb-1">
              查询 A (参考语义态 h_A)
            </label>
            <input
              id="fhrr-query-a"
              type="text"
              value={queryA}
              onChange={(e) => setQueryA(e.target.value)}
              className="w-full px-3 py-2 text-sm border border-slate-300 rounded-md focus:outline-none focus:border-blue-600"
            />
          </div>
          <div>
            <label htmlFor="fhrr-query-b" className="block text-xs font-medium text-slate-700 mb-1">
              查询 B (对抗变体 h_B)
            </label>
            <input
              id="fhrr-query-b"
              type="text"
              value={queryB}
              onChange={(e) => setQueryB(e.target.value)}
              className="w-full px-3 py-2 text-sm border border-slate-300 rounded-md focus:outline-none focus:border-blue-600"
            />
          </div>
        </div>

        <div className="mt-3">
          <button
            type="button"
            onClick={() => void runCompare()}
            disabled={isComparing}
            className="inline-flex items-center gap-1.5 px-4 py-2 text-xs font-medium text-white bg-blue-700 rounded-md hover:bg-blue-800 disabled:opacity-50 cursor-pointer"
          >
            <GitCompare className="w-3.5 h-3.5" />
            {isComparing ? '计算中...' : '执行全息代数对比'}
          </button>
        </div>

        {diag && (
          <div className="mt-5 pt-4 border-t border-slate-100 grid grid-cols-2 lg:grid-cols-4 gap-4">
            <div>
              <div className="text-xs text-slate-500">传统扁平余弦相似度</div>
              <div
                className={`mt-1 font-mono text-xl font-semibold tabular-nums ${
                  diag.naiveCharCosineSimilarity > 0.72 ? 'text-red-700' : 'text-slate-800'
                }`}
              >
                {diag.naiveCharCosineSimilarity.toFixed(4)}
              </div>
              <div className="text-[11px] text-slate-500 mt-0.5">
                {diag.naiveCharCosineSimilarity > 0.72 ? '极易发生语义误命中' : '无碰撞'}
              </div>
            </div>

            <div>
              <div className="text-xs text-slate-500">FHRR 环面相似度 sim_T</div>
              <div className="mt-1 font-mono text-xl font-semibold text-emerald-700 tabular-nums">
                {diag.fhrrTorusSimilarity.toFixed(4)}
              </div>
              <div className="text-[11px] text-slate-500 mt-0.5">
                {Math.abs(diag.fhrrTorusSimilarity) < 0.45 ? '极性/边界已正交分离' : '同构共振'}
              </div>
            </div>

            <div>
              <div className="text-xs text-slate-500">否定算子正交度 |Re&lt;N,1&gt;/D|</div>
              <div className="mt-1 font-mono text-xl font-semibold text-slate-900 tabular-nums">
                {diag.negationOperatorSelfOrthogonality.toFixed(4)}
              </div>
              <div className="text-[11px] text-slate-500 mt-0.5">理论目标 ≈ 0.000</div>
            </div>

            <div>
              <div className="text-xs text-slate-500">算子级类比迁移保真度</div>
              <div className="mt-1 font-mono text-xl font-semibold text-blue-700 tabular-nums">
                {(diag.analogicalTransferAccuracy * 100).toFixed(2)}%
              </div>
              <div className="text-[11px] text-slate-500 mt-0.5">h_A&apos; ⊙ (h_B ⊘ h_A)</div>
            </div>
          </div>
        )}
      </section>

      <section className="bg-white border border-slate-200 rounded-lg p-5">
        <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              原语 2：按业务域分片的快权重 TTT 记忆体状态
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              各域独立维护双头 SiLU+LayerNorm 快权重与动量缓冲区 M_t，防止跨领域梯度冲刷。
            </p>
          </div>
          <div className="text-xs font-mono text-slate-500">
            遗忘门上限 α_t ≤ 0.05 · 梯度裁剪 τ = 1.0
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-xs">
            <thead>
              <tr className="border-b border-slate-200 text-slate-500">
                <th className="py-2 pr-3 font-medium">业务域分片 Domain Shard</th>
                <th className="py-2 px-3 font-medium text-right">TTT 在线更新次数</th>
                <th className="py-2 px-3 font-medium text-right">EMA 认知惊奇度 S_pre</th>
                <th className="py-2 px-3 font-medium text-right">最新遗忘门 α_t</th>
                <th className="py-2 px-3 font-medium text-right">最新梯度范数</th>
                <th className="py-2 pl-3 font-medium text-right">已沉淀双轨骨架</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
              {(metrics?.shards ?? []).map((shard) => (
                <tr key={shard.domain}>
                  <td className="py-2.5 pr-3 font-semibold text-slate-800">{shard.domain}</td>
                  <td className="py-2.5 px-3 text-right text-slate-700">{shard.updateCount}</td>
                  <td className="py-2.5 px-3 text-right text-slate-700">
                    {shard.avgSurprise.toFixed(4)}
                  </td>
                  <td className="py-2.5 px-3 text-right text-emerald-700">
                    {shard.lastForgetAlpha.toFixed(5)}
                  </td>
                  <td className="py-2.5 px-3 text-right text-slate-600">
                    {shard.lastGradNorm.toFixed(4)}
                  </td>
                  <td className="py-2.5 pl-3 text-right text-blue-700 font-semibold">
                    {shard.skeletonCount}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <section className="bg-white border border-slate-200 rounded-lg p-5">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              持久化快照（快权重 + 动量缓冲区 + 角色基 + 层限制映射 + CRC 校准窗）
            </h2>
            <p className="text-xs font-mono text-slate-500 mt-1">
              存储路径：{metrics?.persistencePath ?? './data/edkvm/checkpoint.json'}
              {metrics?.lastCheckpointAt
                ? ` · 最近保存 ${new Date(metrics.lastCheckpointAt).toLocaleTimeString()}`
                : ' · 尚未写入磁盘'}
            </p>
            {persistNotice && (
              <p className="text-xs text-emerald-700 mt-1.5 font-medium">{persistNotice}</p>
            )}
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() => void handlePersist('save')}
              disabled={isPersisting}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-white bg-blue-700 rounded-md hover:bg-blue-800 disabled:opacity-50 cursor-pointer whitespace-nowrap"
            >
              <HardDrive className="w-3.5 h-3.5" />
              保存流形检查点
            </button>
            <button
              type="button"
              onClick={() => void handlePersist('load')}
              disabled={isPersisting}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-slate-700 bg-slate-50 border border-slate-200 rounded-md hover:bg-slate-100 disabled:opacity-50 cursor-pointer whitespace-nowrap"
            >
              <RefreshCw className="w-3.5 h-3.5" />
              从磁盘恢复
            </button>
            <button
              type="button"
              onClick={() => void handlePersist('reset')}
              disabled={isPersisting}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-red-700 bg-white border border-red-200 rounded-md hover:bg-red-50 disabled:opacity-50 cursor-pointer whitespace-nowrap"
            >
              <Trash2 className="w-3.5 h-3.5" />
              重置流形状态
            </button>
          </div>
        </div>
      </section>
    </div>
  );
};
