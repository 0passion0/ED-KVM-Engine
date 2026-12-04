import { useCallback, useEffect, useState } from 'react';
import { edkvmApi } from '../api/client';
import type {
  BenchmarkReport,
  EDKVMMetrics,
  PersistAction,
  QueryTrace,
} from '../types/edkvm';

const WARMUP_QUERIES = [
  '帮我开通 VIP 会员并开启自动续费',
  '帮我开通企业版 VIP 会员，不要自动续费',
  '差旅报销预算 500 元以内，发票齐全，请审批',
  '采购费用预算 300 元以内，凭证完整，请审批',
  '生产环境部署新版本，错误率低于 0.3%，单测通过且处于正常变更窗口',
  '导出客户用户数据，已完成字段脱敏并获得安全审批，请放行',
  'VIP 会员订单 5 天以内，未使用权益，申请全额退款',
  '正式员工工龄满 3 年，查询本年度带薪年假额度',
  '生产集群 CPU 使用率超过 85%，请评估是否触发扩容',
  '已获得主管审批，请为生产数据库授予临时最小访问权限',
  '帮我取消 VIP 会员并关闭自动续费',
  '差旅报销预算 500 元以上，发票齐全，请审批',
  '对公采购预算超过 15000 元，发票齐全，未获高管审批，请审核',
  '生产集群异常，请立即执行版本回滚并锁定发布',
  '请帮我暂停 VIP 会员订阅并冻结计费周期',
  '线上集群 CPU 使用率低于 45%，是否需要弹性扩容',
  '帮我撤销生产数据库访问权限，不要开放权限',
  '生产环境发布新版本，错误率低于 0.2%，但当前处于周五晚封网窗口，请审批',
];

export interface UseEdkvmWorkspaceResult {
  metrics: EDKVMMetrics | null;
  traces: QueryTrace[];
  activeTrace: QueryTrace | null;
  setActiveTrace: (trace: QueryTrace | null) => void;
  benchmarkReport: BenchmarkReport | null;
  isQuerying: boolean;
  isWarmingUp: boolean;
  isBenchmarking: boolean;
  globalError: string | null;
  clearError: () => void;
  refreshState: () => Promise<void>;
  runQuery: (query: string, scope?: { tenantId?: string; userId?: string }) => Promise<void>;
  warmupColdStart: () => Promise<void>;
  runBenchmark: () => Promise<void>;
  runPersistAction: (action: PersistAction) => Promise<string>;
}

/**
 * Workspace state controller orchestrating backend queries, warmup, benchmarks, and persistence.
 */
export function useEdkvmWorkspace(): UseEdkvmWorkspaceResult {
  const [metrics, setMetrics] = useState<EDKVMMetrics | null>(null);
  const [traces, setTraces] = useState<QueryTrace[]>([]);
  const [activeTrace, setActiveTrace] = useState<QueryTrace | null>(null);
  const [benchmarkReport, setBenchmarkReport] = useState<BenchmarkReport | null>(null);
  const [isQuerying, setIsQuerying] = useState(false);
  const [isWarmingUp, setIsWarmingUp] = useState(false);
  const [isBenchmarking, setIsBenchmarking] = useState(false);
  const [globalError, setGlobalError] = useState<string | null>(null);

  const refreshState = useCallback(async () => {
    try {
      const [mData, tData, bData] = await Promise.all([
        edkvmApi.getMetrics(),
        edkvmApi.getTraces(30),
        edkvmApi.getLatestBenchmark(),
      ]);
      setMetrics(mData);
      setTraces(tData);
      setActiveTrace((prev) => prev ?? tData[0] ?? null);
      if (bData) {
        setBenchmarkReport(bData);
      }
    } catch (err) {
      setGlobalError(
        err instanceof Error ? err.message : '无法连接本地 ED-KVM Rust 代理网关服务。'
      );
    }
  }, []);

  useEffect(() => {
    void refreshState();
  }, [refreshState]);

  const runQuery = useCallback(
    async (query: string, scope?: { tenantId?: string; userId?: string }) => {
      setIsQuerying(true);
      setGlobalError(null);
      try {
        const data = await edkvmApi.runQuery(query, true, scope);
        setMetrics(data.metrics);
        setActiveTrace(data.trace);
        setTraces((prev) => [data.trace, ...prev].slice(0, 30));
      } catch (err) {
        setGlobalError(err instanceof Error ? err.message : '查询执行失败');
      } finally {
        setIsQuerying(false);
      }
    },
    []
  );

  const warmupColdStart = useCallback(async () => {
    setIsWarmingUp(true);
    setGlobalError(null);
    try {
      let latestTrace: QueryTrace | null = null;
      let latestMetrics: EDKVMMetrics | null = null;
      const newTraces: QueryTrace[] = [];

      for (const q of WARMUP_QUERIES) {
        const data = await edkvmApi.runQuery(q, true);
        latestTrace = data.trace;
        latestMetrics = data.metrics;
        newTraces.unshift(data.trace);
      }
      if (latestMetrics) setMetrics(latestMetrics);
      if (latestTrace) setActiveTrace(latestTrace);
      if (newTraces.length > 0) {
        setTraces((prev) => [...newTraces, ...prev].slice(0, 30));
      }
    } catch (err) {
      setGlobalError(err instanceof Error ? err.message : '冷启动预热过程中发生异常。');
    } finally {
      setIsWarmingUp(false);
    }
  }, []);

  const runBenchmark = useCallback(async () => {
    setIsBenchmarking(true);
    setGlobalError(null);
    try {
      const report = await edkvmApi.runAdversarialBenchmark();
      setBenchmarkReport(report);
    } catch (err) {
      setGlobalError(err instanceof Error ? err.message : '基准评测执行失败');
    } finally {
      setIsBenchmarking(false);
    }
  }, []);

  const runPersistAction = useCallback(async (action: PersistAction): Promise<string> => {
    try {
      const data = await edkvmApi.persist(action);
      setMetrics(data.metrics);
      if (action === 'reset') {
        setTraces([]);
        setActiveTrace(null);
        return '已清空快权重分片、双轨骨架与 CRC 校准窗，恢复冷启动锁定状态。';
      }
      if (action === 'save') {
        return `检查点已原子写入：${data.savedPath ?? './data/edkvm/checkpoint.json'}`;
      }
      return data.ok ? '已成功从磁盘检查点恢复流形与快权重状态。' : '未找到已保存的检查点文件。';
    } catch (err) {
      const msg = err instanceof Error ? err.message : '持久化操作失败';
      setGlobalError(msg);
      return msg;
    }
  }, []);

  return {
    metrics,
    traces,
    activeTrace,
    setActiveTrace,
    benchmarkReport,
    isQuerying,
    isWarmingUp,
    isBenchmarking,
    globalError,
    clearError: () => setGlobalError(null),
    refreshState,
    runQuery,
    warmupColdStart,
    runBenchmark,
    runPersistAction,
  };
}
