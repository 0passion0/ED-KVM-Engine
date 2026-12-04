import React, { useEffect, useState } from 'react';
import { Play, RotateCcw } from 'lucide-react';
import { edkvmApi } from '../api/client';
import type { QAEvalReport } from '../types/edkvm';

const PRESET_QA_JSON = JSON.stringify(
  [
    {
      问题: '什么是人工智能？',
      模型回答:
        '人工智能（AI）是指让计算机模拟人类智能的技术，使机器能够执行学习、推理、理解和决策等任务。',
    },
    {
      问题: 'Python 中列表和元组有什么区别？',
      模型回答:
        '列表（List）是可变的，可以修改、添加和删除元素；元组（Tuple）是不可变的，创建后不能修改其元素。',
    },
    {
      问题: '什么是机器学习？',
      模型回答:
        '机器学习是人工智能的一个分支，通过算法让计算机从数据中学习规律，并利用学习到的规律进行预测或决策。',
    },
    {
      问题: '什么是 Redis？',
      模型回答:
        'Redis 是一个开源的内存数据存储系统，常用于缓存、消息队列和数据库等场景，支持多种数据结构。',
    },
    {
      问题: 'Python 如何读取 JSON 文件？',
      模型回答:
        '可以使用 Python 内置的 json 模块，通过 json.load() 方法读取 JSON 文件，并将其转换为 Python 对象。',
    },
    {
      问题: '什么是 HTTP 和 HTTPS？',
      模型回答:
        'HTTP 是一种超文本传输协议，HTTPS 是在 HTTP 基础上增加 TLS 加密机制的安全通信协议。',
    },
    {
      问题: '什么是数据库索引？',
      模型回答:
        '数据库索引是一种用于提高数据查询效率的数据结构，可以减少数据库检索数据时需要扫描的记录数量。',
    },
    {
      问题: '什么是 Docker？',
      模型回答:
        'Docker 是一个容器化平台，可以将应用程序及其依赖打包到容器中，实现应用的快速部署和环境一致性。',
    },
  ],
  null,
  2
);

const PRESET_QUESTIONS_JSON = JSON.stringify(
  [
    { 问题: '人工智能具体指什么？', expectedQaIndex: 0 },
    { 问题: 'AI 是什么技术？', expectedQaIndex: 0 },
    { 问题: 'Python 的 List 和 Tuple 有哪些不同？', expectedQaIndex: 1 },
    { 问题: '元组与列表在 Python 中有什么区别？', expectedQaIndex: 1 },
    { 问题: '机器学习的概念是什么？', expectedQaIndex: 2 },
    { 问题: '机器学习主要是用来做什么的？', expectedQaIndex: 2 },
    { 问题: 'Redis 是什么工具？', expectedQaIndex: 3 },
    { 问题: 'Redis 通常用于哪些场景？', expectedQaIndex: 3 },
    { 问题: '如何通过 Python 加载 JSON 文件？', expectedQaIndex: 4 },
    { 问题: 'Python 读取 JSON 数据应该使用什么方法？', expectedQaIndex: 4 },
    { 问题: 'HTTPS 和 HTTP 有什么差异？', expectedQaIndex: 5 },
    { 问题: 'HTTP 协议和 HTTPS 协议有什么区别？', expectedQaIndex: 5 },
    { 问题: '数据库索引有什么作用？', expectedQaIndex: 6 },
    { 问题: '为什么数据库需要建立索引？', expectedQaIndex: 6 },
    { 问题: 'Docker 是用来做什么的？', expectedQaIndex: 7 },
    { 问题: '什么是容器化技术 Docker？', expectedQaIndex: 7 },
  ],
  null,
  2
);

export const CustomQaEvalPanel: React.FC = () => {
  const [qaText, setQaText] = useState(PRESET_QA_JSON);
  const [questionsText, setQuestionsText] = useState(PRESET_QUESTIONS_JSON);
  const [preWarmCrc, setPreWarmCrc] = useState(true);
  const [isRunning, setIsRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [report, setReport] = useState<QAEvalReport | null>(null);

  const runEval = async (overridePreWarm?: boolean) => {
    setIsRunning(true);
    setError(null);
    try {
      const qa_list = JSON.parse(qaText) as Array<Record<string, unknown>>;
      const question_list = JSON.parse(questionsText) as Array<Record<string, unknown> | string>;
      const data = await edkvmApi.runQaEval({
        qa_list,
        question_list,
        preWarmCrc: overridePreWarm ?? preWarmCrc,
        cosineThreshold: 0.72,
      });
      setReport(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'JSON 解析或请求失败');
    } finally {
      setIsRunning(false);
    }
  };

  useEffect(() => {
    void runEval(true);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  return (
    <div className="space-y-6">
      <section className="bg-white border border-slate-200 rounded-lg p-5">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-3 mb-4">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">
              自定义 QA 知识库注入与跨表述泛化实测（qa_list → question_list）
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              将已核验 QA 知识库写入 FHRR + TTT 流形后，对比「传统余弦缓存 (阈值 0.72)」与「ED-KVM」在同义改写、中英混杂与语序倒置下的命中率与准确率。
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2 shrink-0">
            <label className="inline-flex items-center gap-2 text-xs text-slate-700 border border-slate-200 rounded-md px-3 py-1.5 bg-slate-50 cursor-pointer">
              <input
                type="checkbox"
                checked={preWarmCrc}
                onChange={(e) => {
                  const next = e.target.checked;
                  setPreWarmCrc(next);
                  void runEval(next);
                }}
                className="accent-blue-700"
              />
              <span>已完成 CRC 校准（解除 n₀=17 冷启动锁）</span>
            </label>

            <button
              type="button"
              onClick={() => {
                setQaText(PRESET_QA_JSON);
                setQuestionsText(PRESET_QUESTIONS_JSON);
              }}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-200 rounded-md hover:bg-slate-50 cursor-pointer"
            >
              <RotateCcw className="w-3.5 h-3.5" />
              重置预设
            </button>

            <button
              type="button"
              onClick={() => void runEval()}
              disabled={isRunning}
              className="inline-flex items-center gap-1.5 px-4 py-1.5 text-xs font-medium text-white bg-blue-700 rounded-md hover:bg-blue-800 disabled:opacity-50 cursor-pointer"
            >
              <Play className="w-3.5 h-3.5" />
              {isRunning ? '实测中...' : '运行实测对比'}
            </button>
          </div>
        </div>

        {error && (
          <div className="mb-4 px-3 py-2 text-xs text-red-700 bg-red-50 border border-red-200 rounded-md">
            {error}
          </div>
        )}

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          <div>
            <label
              htmlFor="qa-seed-json"
              className="block text-xs font-medium text-slate-700 mb-1.5"
            >
              种子知识库 qa_list（问题 + 模型回答）
            </label>
            <textarea
              id="qa-seed-json"
              rows={7}
              value={qaText}
              onChange={(e) => setQaText(e.target.value)}
              className="w-full p-2.5 font-mono text-[11px] bg-slate-50 border border-slate-200 rounded-md focus:outline-none focus:border-blue-600"
            />
          </div>
          <div>
            <label
              htmlFor="qa-questions-json"
              className="block text-xs font-medium text-slate-700 mb-1.5"
            >
              测试问题集 question_list（同义改写 / 语序调换 / 中英混用）
            </label>
            <textarea
              id="qa-questions-json"
              rows={7}
              value={questionsText}
              onChange={(e) => setQuestionsText(e.target.value)}
              className="w-full p-2.5 font-mono text-[11px] bg-slate-50 border border-slate-200 rounded-md focus:outline-none focus:border-blue-600"
            />
          </div>
        </div>
      </section>

      {report && (
        <>
          <section className="grid grid-cols-2 lg:grid-cols-4 bg-white border border-slate-200 rounded-lg divide-y lg:divide-y-0 lg:divide-x divide-slate-200">
            <div className="p-4">
              <div className="text-xs font-medium text-slate-500">ED-KVM 本地命中率</div>
              <div className="mt-1.5 flex items-baseline gap-2">
                <span className="font-mono text-2xl font-semibold text-emerald-700 tabular-nums">
                  {(report.edkvm.hitRate * 100).toFixed(1)}%
                </span>
                <span className="text-xs font-mono text-emerald-700">
                  {report.edkvm.localDirectCount}/{report.queryCount} 命中
                </span>
              </div>
              <div className="mt-1 text-xs text-slate-500 font-mono tabular-nums">
                平均耗时 {report.edkvm.avgLatencyMs} ms · λ_t = {report.edkvm.lambdaT.toFixed(2)}
              </div>
            </div>

            <div className="p-4">
              <div className="text-xs font-medium text-slate-500">传统余弦缓存命中率</div>
              <div className="mt-1.5 flex items-baseline gap-2">
                <span className="font-mono text-2xl font-semibold text-red-700 tabular-nums">
                  {(report.cosine.hitRate * 100).toFixed(1)}%
                </span>
                <span className="text-xs font-mono text-slate-500">
                  {report.cosine.hitCount}/{report.queryCount} 命中
                </span>
              </div>
              <div className="mt-1 text-xs text-slate-500 font-mono tabular-nums">
                平均余弦相似度 {report.cosine.avgSim.toFixed(3)}（阈值 0.72）
              </div>
            </div>

            <div className="p-4">
              <div className="text-xs font-medium text-slate-500">ED-KVM 等效智力 / 准确率</div>
              <div className="mt-1.5 flex items-baseline gap-2">
                <span className="font-mono text-2xl font-semibold text-blue-700 tabular-nums">
                  {(report.edkvm.avgIntel * 100).toFixed(1)}%
                </span>
                <span className="text-xs text-emerald-700 font-medium">
                  主题匹配 {(report.edkvm.accuracy * 100).toFixed(0)}%
                </span>
              </div>
              <div className="mt-1 text-xs text-slate-500 font-mono tabular-nums">
                平均 FHRR sim_T = {report.edkvm.avgHoloSim.toFixed(4)}
              </div>
            </div>

            <div className="p-4">
              <div className="text-xs font-medium text-slate-500">上游 Token 节省对比</div>
              <div className="mt-1.5 flex items-baseline gap-2">
                <span className="font-mono text-2xl font-semibold text-slate-900 tabular-nums">
                  {(report.edkvm.tokenSavingsRatio * 100).toFixed(1)}%
                </span>
                <span className="text-xs text-slate-500 font-mono">
                  vs 余弦 {(report.cosine.tokenSavingsRatio * 100).toFixed(1)}%
                </span>
              </div>
              <div className="mt-1 text-xs text-slate-500">
                {report.preWarmedCrc ? '已校准稳态模式' : '严格冷启动安全锁模式'}
              </div>
            </div>
          </section>

          <section className="bg-white border border-slate-200 rounded-lg p-5">
            <h3 className="text-sm font-semibold text-slate-900 mb-3">
              逐条测试明细（共 {report.queryCount} 条，种子库 {report.seedCount} 条）
            </h3>
            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse text-xs">
                <thead>
                  <tr className="bg-slate-50 border-y border-slate-200 text-slate-500">
                    <th className="py-2 px-2 font-medium">#</th>
                    <th className="py-2 px-2 font-medium">测试问题</th>
                    <th className="py-2 px-2 font-medium text-right">余弦相似度</th>
                    <th className="py-2 px-2 font-medium">余弦缓存</th>
                    <th className="py-2 px-2 font-medium text-right">FHRR sim_T</th>
                    <th className="py-2 px-2 font-medium">ED-KVM 路由</th>
                    <th className="py-2 px-2 font-medium text-right">等效智力</th>
                    <th className="py-2 px-2 font-medium">ED-KVM 输出摘要</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {report.items.map((item) => (
                    <tr key={item.index} className="hover:bg-slate-50/70">
                      <td className="py-2 px-2 font-mono text-slate-500 whitespace-nowrap">
                        Q{String(item.index).padStart(2, '0')}
                      </td>
                      <td className="py-2 px-2 text-slate-900 font-medium whitespace-nowrap">
                        {item.question}
                      </td>
                      <td className="py-2 px-2 text-right font-mono text-slate-600 tabular-nums whitespace-nowrap">
                        {item.cosineSim.toFixed(3)}
                      </td>
                      <td
                        className={`py-2 px-2 font-mono whitespace-nowrap ${
                          item.cosineHit ? 'text-emerald-700' : 'text-red-700'
                        }`}
                      >
                        {item.cosineHit ? 'HIT' : 'MISS'}
                      </td>
                      <td className="py-2 px-2 text-right font-mono text-blue-700 font-semibold tabular-nums whitespace-nowrap">
                        {item.edkvmHoloSim.toFixed(3)}
                      </td>
                      <td
                        className={`py-2 px-2 font-mono whitespace-nowrap ${
                          item.edkvmRoute === 'LOCAL_DIRECT'
                            ? 'text-emerald-700 font-semibold'
                            : 'text-slate-600'
                        }`}
                      >
                        {item.edkvmRoute === 'LOCAL_DIRECT' ? 'Path A · 本地直出' : 'Path C · 全量穿透'}
                      </td>
                      <td className="py-2 px-2 text-right font-mono text-emerald-700 font-semibold tabular-nums whitespace-nowrap">
                        {(item.edkvmIntel * 100).toFixed(0)}%
                      </td>
                      <td
                        className="py-2 px-2 text-slate-600 max-w-xs truncate"
                        title={item.edkvmResponse}
                      >
                        {item.edkvmResponse}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        </>
      )}
    </div>
  );
};
