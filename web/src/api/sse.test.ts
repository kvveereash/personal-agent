import {describe, expect, it} from 'vitest';

import {SSEParser, streamMessage, type ChatEvent} from './sse';
import {apiError, fakeApi, sse} from '../test/fakeApi';

const DONE = {kind: 'answer', text: 'Final words.', route: 'chat', model: 'Qwen', seconds: 1.2, notes: [], sources: [],
  facts: []};

describe('the SSE parser', () => {
  it('reads every W4 event, skips keep-alives and unknown events, and waits for split events to finish', () => {
    const parser = new SSEParser();
    const text = ': keep-alive\n\nevent: start\ndata: {"chat_id":"c1"}\n\nevent: status\ndata: {"stage":"Writing the '
      + 'reply...","model":"Qwen"}\n\nevent: mystery\ndata: {}\n\nevent: delta\ndata: {"text":"Hel"}\n\nevent: rep'
      + 'lace\ndata: {"text":"Hello"}\n\nevent: confirm\ndata: {"question":"Delete #1?"}\n\nevent: done\ndata: '
      + JSON.stringify(DONE) + '\n\n';
    const events: ChatEvent[] = [];
    for (let i = 0; i < text.length; i += 7) events.push(...parser.push(text.slice(i, i + 7))); // arbitrary splits
    expect(events.map(e => e.type)).toEqual(['start', 'status', 'delta', 'replace', 'confirm', 'done']);
    expect(events[1]).toEqual({type: 'status', stage: 'Writing the reply...', model: 'Qwen'});
    expect(events.at(-1)).toEqual({type: 'done', reply: DONE});
  });

  it('accepts CRLF line endings and ignores broken JSON', () => {
    const parser = new SSEParser();
    expect(parser.push('event: delta\r\ndata: {"text":"a"}\r\n\r\nevent: delta\r\ndata: {broken\r\n\r\n'))
      .toEqual([{type: 'delta', text: 'a'}]);
  });
});

describe('streaming a message', () => {
  it('ends with done when the reply arrives', async () => {
    fakeApi(() => sse([['start', {chat_id: 'c1'}], ['delta', {text: 'Hi'}], ['done', DONE]], {split: true}));
    const seen: string[] = [];
    expect(await streamMessage('hello', e => seen.push(e.type))).toBe('done');
    expect(seen).toEqual(['start', 'delta', 'done']);
  });

  it('reports a cut stream instead of throwing, so the caller recovers without resending', async () => {
    const api_ = fakeApi(() => sse([['start', {chat_id: 'c1'}], ['delta', {text: 'Hi'}], ['done', DONE]],
      {cutAfter: 2}));
    expect(await streamMessage('hello', () => undefined)).toBe('cut');
    expect(api_.fetch).toHaveBeenCalledTimes(1);
  });

  it('throws the refusal when the backend refuses before streaming (409 busy)', async () => {
    fakeApi(() => apiError(409, 'busy', 'Your previous message is still being answered.'));
    await expect(streamMessage('hello', () => undefined)).rejects.toMatchObject({status: 409, code: 'busy'});
  });
});
