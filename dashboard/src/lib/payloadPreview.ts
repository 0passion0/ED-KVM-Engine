export interface ParsedToolCall {
  id?: string;
  name: string;
  argumentsText: string;
}

export interface ParsedRequestMessage {
  index: number;
  role: string;
  content: string;
  name?: string;
  toolCallId?: string;
  toolCalls?: ParsedToolCall[];
}

export interface ParsedRequestTool {
  name: string;
  description?: string;
  parametersJson?: string;
}

export interface ParsedRequestPayload {
  kind: 'json' | 'raw' | 'empty';
  prettyJson: string;
  rawText: string;
  byteSize: number;
  byteLabel: string;
  model?: string;
  stream?: boolean;
  temperature?: number;
  maxTokens?: number;
  messages: ParsedRequestMessage[];
  tools: ParsedRequestTool[];
  promptText?: string;
}

export interface ParsedResponsePayload {
  kind: 'json' | 'raw' | 'empty';
  prettyJson: string;
  rawText: string;
  byteSize: number;
  byteLabel: string;
  id?: string;
  model?: string;
  object?: string;
  finishReason?: string;
  assistantContent: string;
  toolCalls: ParsedToolCall[];
  usage?: {
    promptTokens?: number;
    completionTokens?: number;
    totalTokens?: number;
    cachedTokens?: number;
  };
  edkvm?: Record<string, unknown>;
  error?: {
    status?: number | string;
    type?: string;
    code?: string;
    message: string;
  };
}

const utf8Encoder = new TextEncoder();

export function getUtf8ByteSize(raw?: string | null): number {
  if (!raw) return 0;
  return utf8Encoder.encode(raw).length;
}

export function formatByteSize(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return '0 B';
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function formatJsonInlineOrPretty(raw: unknown): string {
  if (typeof raw === 'string') {
    const trimmed = raw.trim();
    if ((trimmed.startsWith('{') && trimmed.endsWith('}')) || (trimmed.startsWith('[') && trimmed.endsWith(']'))) {
      try {
        return JSON.stringify(JSON.parse(trimmed), null, 2);
      } catch {
        return raw;
      }
    }
    return raw;
  }
  if (raw == null) return '';
  return JSON.stringify(raw, null, 2);
}

export function extractMessageContent(content: unknown): string {
  if (typeof content === 'string') return content;
  if (Array.isArray(content)) {
    const parts: string[] = [];
    for (const part of content) {
      if (typeof part === 'string') {
        parts.push(part);
      } else if (isRecord(part)) {
        if (typeof part.text === 'string') {
          parts.push(part.text);
        } else if (typeof part.type === 'string') {
          parts.push(`[${part.type}] ${JSON.stringify(part)}`);
        } else {
          parts.push(JSON.stringify(part));
        }
      }
    }
    return parts.join('\n');
  }
  if (isRecord(content)) {
    return JSON.stringify(content, null, 2);
  }
  return '';
}

function parseToolCallsList(rawCalls: unknown): ParsedToolCall[] {
  if (!Array.isArray(rawCalls)) return [];
  const results: ParsedToolCall[] = [];
  for (const item of rawCalls) {
    if (!isRecord(item)) continue;
    const fn = isRecord(item.function) ? item.function : undefined;
    const name =
      (fn && typeof fn.name === 'string' && fn.name) ||
      (typeof item.name === 'string' && item.name) ||
      'unknown_tool';
    const rawArgs = fn ? fn.arguments : item.arguments;
    results.push({
      id: typeof item.id === 'string' ? item.id : undefined,
      name,
      argumentsText: formatJsonInlineOrPretty(rawArgs),
    });
  }
  return results;
}

export function parseRequestPayload(raw?: string | null): ParsedRequestPayload {
  const rawText = raw ?? '';
  const byteSize = getUtf8ByteSize(rawText);
  const byteLabel = formatByteSize(byteSize);
  const trimmed = rawText.trim();

  if (!trimmed) {
    return {
      kind: 'empty',
      prettyJson: '',
      rawText: '',
      byteSize: 0,
      byteLabel: '0 B',
      messages: [],
      tools: [],
    };
  }

  let parsed: unknown;
  try {
    parsed = JSON.parse(trimmed);
  } catch {
    return {
      kind: 'raw',
      prettyJson: rawText,
      rawText,
      byteSize,
      byteLabel,
      messages: [],
      tools: [],
    };
  }

  const prettyJson = JSON.stringify(parsed, null, 2);
  if (!isRecord(parsed)) {
    return {
      kind: 'json',
      prettyJson,
      rawText,
      byteSize,
      byteLabel,
      messages: [],
      tools: [],
    };
  }

  const messages: ParsedRequestMessage[] = [];
  if (Array.isArray(parsed.messages)) {
    parsed.messages.forEach((msg, index) => {
      if (!isRecord(msg)) return;
      const toolCalls = parseToolCallsList(msg.tool_calls);
      messages.push({
        index,
        role: typeof msg.role === 'string' ? msg.role : 'unknown',
        content: extractMessageContent(msg.content),
        name: typeof msg.name === 'string' ? msg.name : undefined,
        toolCallId: typeof msg.tool_call_id === 'string' ? msg.tool_call_id : undefined,
        toolCalls: toolCalls.length > 0 ? toolCalls : undefined,
      });
    });
  }

  const tools: ParsedRequestTool[] = [];
  if (Array.isArray(parsed.tools)) {
    for (const tool of parsed.tools) {
      if (!isRecord(tool)) continue;
      const fn = isRecord(tool.function) ? tool.function : tool;
      const name = typeof fn.name === 'string' ? fn.name : 'unknown_tool';
      const description = typeof fn.description === 'string' ? fn.description : undefined;
      const parametersJson = fn.parameters != null ? JSON.stringify(fn.parameters, null, 2) : undefined;
      tools.push({ name, description, parametersJson });
    }
  }

  let promptText: string | undefined;
  if (typeof parsed.prompt === 'string') {
    promptText = parsed.prompt;
  } else if (typeof parsed.input === 'string') {
    promptText = parsed.input;
  }

  return {
    kind: 'json',
    prettyJson,
    rawText,
    byteSize,
    byteLabel,
    model: typeof parsed.model === 'string' ? parsed.model : undefined,
    stream: typeof parsed.stream === 'boolean' ? parsed.stream : undefined,
    temperature: typeof parsed.temperature === 'number' ? parsed.temperature : undefined,
    maxTokens:
      typeof parsed.max_tokens === 'number'
        ? parsed.max_tokens
        : typeof parsed.max_completion_tokens === 'number'
          ? parsed.max_completion_tokens
          : undefined,
    messages,
    tools,
    promptText,
  };
}

export function parseResponsePayload(raw?: string | null): ParsedResponsePayload {
  const rawText = raw ?? '';
  const byteSize = getUtf8ByteSize(rawText);
  const byteLabel = formatByteSize(byteSize);
  const trimmed = rawText.trim();

  if (!trimmed) {
    return {
      kind: 'empty',
      prettyJson: '',
      rawText: '',
      byteSize: 0,
      byteLabel: '0 B',
      assistantContent: '',
      toolCalls: [],
    };
  }

  let parsed: unknown;
  try {
    parsed = JSON.parse(trimmed);
  } catch {
    return {
      kind: 'raw',
      prettyJson: rawText,
      rawText,
      byteSize,
      byteLabel,
      assistantContent: '',
      toolCalls: [],
    };
  }

  const prettyJson = JSON.stringify(parsed, null, 2);
  if (!isRecord(parsed)) {
    return {
      kind: 'json',
      prettyJson,
      rawText,
      byteSize,
      byteLabel,
      assistantContent: '',
      toolCalls: [],
    };
  }

  let errorInfo: ParsedResponsePayload['error'];
  if (isRecord(parsed.error)) {
    errorInfo = {
      status:
        typeof parsed.error.status === 'number' || typeof parsed.error.status === 'string'
          ? parsed.error.status
          : undefined,
      type: typeof parsed.error.type === 'string' ? parsed.error.type : undefined,
      code: typeof parsed.error.code === 'string' ? parsed.error.code : undefined,
      message:
        typeof parsed.error.message === 'string'
          ? parsed.error.message
          : JSON.stringify(parsed.error),
    };
  } else if (typeof parsed.error === 'string') {
    errorInfo = { message: parsed.error };
  }

  let assistantContent = '';
  let toolCalls: ParsedToolCall[] = [];
  let finishReason: string | undefined;

  if (Array.isArray(parsed.choices) && parsed.choices.length > 0 && isRecord(parsed.choices[0])) {
    const firstChoice = parsed.choices[0];
    finishReason = typeof firstChoice.finish_reason === 'string' ? firstChoice.finish_reason : undefined;
    const msg = isRecord(firstChoice.message)
      ? firstChoice.message
      : isRecord(firstChoice.delta)
        ? firstChoice.delta
        : undefined;
    if (msg) {
      assistantContent = extractMessageContent(msg.content);
      toolCalls = parseToolCallsList(msg.tool_calls);
    } else if (typeof firstChoice.text === 'string') {
      assistantContent = firstChoice.text;
    }
  } else if (typeof parsed.output_text === 'string') {
    assistantContent = parsed.output_text;
  }

  let usage: ParsedResponsePayload['usage'];
  if (isRecord(parsed.usage)) {
    const details = isRecord(parsed.usage.prompt_tokens_details) ? parsed.usage.prompt_tokens_details : undefined;
    usage = {
      promptTokens: typeof parsed.usage.prompt_tokens === 'number' ? parsed.usage.prompt_tokens : undefined,
      completionTokens: typeof parsed.usage.completion_tokens === 'number' ? parsed.usage.completion_tokens : undefined,
      totalTokens: typeof parsed.usage.total_tokens === 'number' ? parsed.usage.total_tokens : undefined,
      cachedTokens: details && typeof details.cached_tokens === 'number' ? details.cached_tokens : undefined,
    };
  }

  return {
    kind: 'json',
    prettyJson,
    rawText,
    byteSize,
    byteLabel,
    id: typeof parsed.id === 'string' ? parsed.id : undefined,
    model: typeof parsed.model === 'string' ? parsed.model : undefined,
    object: typeof parsed.object === 'string' ? parsed.object : undefined,
    finishReason,
    assistantContent,
    toolCalls,
    usage,
    edkvm: isRecord(parsed.edkvm) ? parsed.edkvm : undefined,
    error: errorInfo,
  };
}
