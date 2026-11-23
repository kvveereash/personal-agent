// Server-Sent Events from POST /api/chat/messages (W4): start, status, delta, replace, confirm, done, and ": keep-alive"
// comments. EventSource can't send a POST body or the CSRF header, so the stream is read from fetch's body.
//
// The stream only reads: the engine finishes, saves and accounts for the message on its own thread whatever happens
// here. So a stream that breaks is never sent again; the caller asks GET /api/chat for the reply instead.

import {raw} from './client';
import type {Reply} from './types';

export type ChatEvent =
  | {type: 'start'; chat_id: string}
  | {type: 'status'; stage: string; model: string | null}
  | {type: 'delta'; text: string}
  | {type: 'replace'; text: string}
  | {type: 'confirm'; question: string}
  | {type: 'done'; reply: Reply};

/** Turns raw SSE text into events, keeping whatever is unfinished for the next chunk. Unknown events are skipped. */
export class SSEParser {
  private buffer = '';

  push(chunk: string): ChatEvent[] {
    this.buffer += chunk.replaceAll('\r\n', '\n');
    const events: ChatEvent[] = [];
    let end = this.buffer.indexOf('\n\n');
    while (end !== -1) {
      const block = this.buffer.slice(0, end);
      this.buffer = this.buffer.slice(end + 2);
      const event = parseBlock(block);
      if (event) events.push(event);
      end = this.buffer.indexOf('\n\n');
    }
    return events;
  }
}

function parseBlock(block: string): ChatEvent | null {
  let name = 'message';
  const data: string[] = [];
  for (const line of block.split('\n')) {
    if (!line || line.startsWith(':')) continue; // a comment: the keep-alive
    const colon = line.indexOf(':');
    const field = colon === -1 ? line : line.slice(0, colon);
    const value = colon === -1 ? '' : line.slice(colon + 1).replace(/^ /, '');
    if (field === 'event') name = value;
    else if (field === 'data') data.push(value);
  }
  if (data.length === 0) return null;
  let payload: Record<string, unknown>;
  try {
    payload = JSON.parse(data.join('\n'));
  } catch {
    return null;
  }
  switch (name) {
    case 'start':
      return {type: 'start', chat_id: String(payload.chat_id ?? '')};
    case 'status':
      return {type: 'status', stage: String(payload.stage ?? ''), model: (payload.model as string | null) ?? null};
    case 'delta':
      return {type: 'delta', text: String(payload.text ?? '')};
    case 'replace':
      return {type: 'replace', text: String(payload.text ?? '')};
    case 'confirm':
      return {type: 'confirm', question: String(payload.question ?? '')};
    case 'done':
      return {type: 'done', reply: payload as unknown as Reply};
    default:
      return null;
  }
}

export type StreamEnd = 'done' | 'cut'; // done: the reply arrived; cut: the stream ended or broke before it

/** Sends one message and feeds its events to onEvent. Refusals before the stream (401, 409, 422, 503) throw ApiError. */
export async function streamMessage(
  text: string,
  onEvent: (event: ChatEvent) => void,
  signal?: AbortSignal,
): Promise<StreamEnd> {
  const response = await raw('POST', '/api/chat/messages', {body: {text}, signal});
  const reader = response.body?.getReader();
  if (!reader) return 'cut';
  const decoder = new TextDecoder();
  const parser = new SSEParser();
  try {
    for (;;) {
      const {value, done} = await reader.read();
      if (done) break;
      for (const event of parser.push(decoder.decode(value, {stream: true}))) {
        onEvent(event);
        if (event.type === 'done') return 'done';
      }
    }
  } catch {
    return 'cut'; // the connection broke: the reply is still being finished and saved on the server
  }
  return 'cut';
}
