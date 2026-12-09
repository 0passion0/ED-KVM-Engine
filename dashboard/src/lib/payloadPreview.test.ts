import test from 'node:test';
import assert from 'node:assert/strict';
import { formatByteSize, parseRequestPayload, parseResponsePayload } from './payloadPreview.ts';

test('formatByteSize formats B, KB, and MB cleanly', () => {
  assert.equal(formatByteSize(0), '0 B');
  assert.equal(formatByteSize(512), '512 B');
  assert.equal(formatByteSize(2048), '2.0 KB');
  assert.equal(formatByteSize(1572864), '1.50 MB');
});

test('parseRequestPayload extracts OpenAI messages, tool definitions, and model metadata', () => {
  const payload = parseRequestPayload(
    JSON.stringify({
      model: 'gemini-4-hydrogen-low',
      stream: true,
      temperature: 0.2,
      max_tokens: 1024,
      messages: [
        { role: 'system', content: 'You are a helpful assistant.' },
        { role: 'user', content: [{ type: 'text', text: '今天北京天气如何？' }] },
        {
          role: 'assistant',
          content: null,
          tool_calls: [
            {
              id: 'call_1',
              type: 'function',
              function: { name: 'get_weather', arguments: '{"city":"北京"}' },
            },
          ],
        },
        { role: 'tool', tool_call_id: 'call_1', content: '{"temp": 22}' },
      ],
      tools: [
        {
          type: 'function',
          function: {
            name: 'get_weather',
            description: 'Fetch weather',
            parameters: { type: 'object', properties: { city: { type: 'string' } } },
          },
        },
      ],
    }),
  );

  assert.equal(payload.kind, 'json');
  assert.equal(payload.model, 'gemini-4-hydrogen-low');
  assert.equal(payload.stream, true);
  assert.equal(payload.temperature, 0.2);
  assert.equal(payload.maxTokens, 1024);
  assert.equal(payload.messages.length, 4);
  assert.equal(payload.messages[1].content, '今天北京天气如何？');
  assert.equal(payload.messages[2].toolCalls?.[0].name, 'get_weather');
  assert.match(payload.messages[2].toolCalls?.[0].argumentsText || '', /"city": "北京"/);
  assert.equal(payload.messages[3].toolCallId, 'call_1');
  assert.equal(payload.tools.length, 1);
  assert.equal(payload.tools[0].name, 'get_weather');
  assert.ok(payload.byteSize > 0);
});

test('parseResponsePayload extracts assistant content, tool_calls, usage, and edkvm block', () => {
  const payload = parseResponsePayload(
    JSON.stringify({
      id: 'chatcmpl_123',
      object: 'chat.completion.stream',
      model: 'gemini-4-hydrogen-low',
      choices: [
        {
          index: 0,
          message: {
            role: 'assistant',
            content: '北京今天晴朗，22℃。',
            tool_calls: [
              {
                id: 'call_99',
                type: 'function',
                function: { name: 'get_realtime_weather', arguments: '{"city":"北京"}' },
              },
            ],
          },
          finish_reason: 'tool_calls',
        },
      ],
      usage: {
        prompt_tokens: 120,
        completion_tokens: 30,
        total_tokens: 150,
        prompt_tokens_details: { cached_tokens: 80 },
      },
      edkvm: { route: 'SURGICAL_PATCH', cache_tier: 'L2_GLOBAL_SHARED' },
    }),
  );

  assert.equal(payload.kind, 'json');
  assert.equal(payload.id, 'chatcmpl_123');
  assert.equal(payload.finishReason, 'tool_calls');
  assert.equal(payload.assistantContent, '北京今天晴朗，22℃。');
  assert.equal(payload.toolCalls.length, 1);
  assert.equal(payload.toolCalls[0].name, 'get_realtime_weather');
  assert.equal(payload.usage?.cachedTokens, 80);
  assert.equal(payload.edkvm?.route, 'SURGICAL_PATCH');
});

test('parseResponsePayload extracts upstream error object and handles null or truncated payloads', () => {
  const errPayload = parseResponsePayload(
    JSON.stringify({
      error: { status: 502, code: 'upstream_timeout', message: 'Upstream timed out' },
    }),
  );
  assert.equal(errPayload.kind, 'json');
  assert.equal(errPayload.error?.status, 502);
  assert.equal(errPayload.error?.message, 'Upstream timed out');

  const emptyReq = parseRequestPayload(null);
  assert.equal(emptyReq.kind, 'empty');
  assert.equal(emptyReq.byteLabel, '0 B');

  const truncatedResp = parseResponsePayload('{"id":"req_partial","choices":[{"message":{"content":"你好...[TRUNCATED]');
  assert.equal(truncatedResp.kind, 'raw');
  assert.match(truncatedResp.rawText, /TRUNCATED/);
});
