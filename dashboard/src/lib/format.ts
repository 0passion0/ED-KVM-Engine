export function formatCompactNumber(value: number): string {
  const n = Number(value || 0);
  if (Math.abs(n) >= 1_000_000_000) return `${(n / 1_000_000_000).toFixed(2)}B`;
  if (Math.abs(n) >= 1_000_000) return `${(n / 1_000_000).toFixed(1)}M`;
  if (Math.abs(n) >= 1_000) return `${(n / 1_000).toFixed(1)}k`;
  return n.toLocaleString('en-US', { maximumFractionDigits: 0 });
}

export function formatUsd(value: number): string {
  const n = Number(value || 0);
  if (Math.abs(n) > 0 && Math.abs(n) < 0.01) {
    return `$${n.toFixed(4)}`;
  }
  return `$${n.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
}

export function formatDurationMs(ms: number): string {
  const n = Number(ms || 0);
  if (n >= 1000) return `${(n / 1000).toFixed(2)}s`;
  return `${Math.round(n)}ms`;
}

export function formatBytes(bytes: number): string {
  if (!bytes) return '0 B';
  const units = ['B', 'KB', 'MB', 'GB'];
  let idx = 0;
  let val = bytes;
  while (val >= 1024 && idx < units.length - 1) {
    val /= 1024;
    idx++;
  }
  return `${val.toFixed(idx === 0 ? 0 : 1)} ${units[idx]}`;
}

export function formatTimeShort(tsMs: number): string {
  const d = new Date(tsMs);
  return d.toLocaleTimeString('zh-CN', { hour12: false });
}

export function formatDateTime(tsMs: number): string {
  const d = new Date(tsMs);
  return d.toLocaleString('zh-CN', { hour12: false });
}
