// A stand-in for the FastAPI backend in component tests: routes answer with the shapes the real API returns (the same
// fields the backend tests check), and every request is recorded so a test can see exactly what was sent, with which
// headers, and how many times. Nothing reaches a network.

import {vi} from 'vitest';

export interface Call {
  method: string;
  path: string;
  headers: Record<string, string>;
  body: unknown;
}

type Answer = Response | (() => Response | Promise<Response>);
export type Handler = (call: Call) => Answer | undefined;

export function json(body: unknown, status = 200): Response {
  return new Response(status === 204 ? null : JSON.stringify(body), {
    status,
    headers: {'Content-Type': 'application/json'},
  });
}

export function apiError(status: number, code: string, message: string): Response {
  return json({error: {code, message}}, status);
}

/** An SSE response whose events arrive as separate chunks (as a real stream does), optionally cut before the end. */
export function sse(events: [string, unknown][], options: {cutAfter?: number; split?: boolean} = {}): Response {
  const encoder = new TextEncoder();
  const blocks = events.map(([event, data]) => `event: ${event}\ndata: ${JSON.stringify(data)}\n\n`);
  const chunks: string[] = [': keep-alive\n\n'];
  for (const block of blocks) {
    if (options.split) chunks.push(block.slice(0, 7), block.slice(7)); // an event split across two reads
    else chunks.push(block);
  }
  const limit = options.cutAfter != null ? options.cutAfter + 1 : chunks.length;
  let i = 0;
  const body = new ReadableStream<Uint8Array>({
    pull(controller) {
      if (i < Math.min(limit, chunks.length)) {
        controller.enqueue(encoder.encode(chunks[i++]));
      } else if (options.cutAfter != null) {
        controller.error(new TypeError('network error')); // the connection broke
      } else {
        controller.close();
      }
    },
  });
  return new Response(body, {status: 200, headers: {'Content-Type': 'text/event-stream'}});
}

export const ME = {display_name: 'Alice Test', email: 'alice@example.test', signed_in_at: '2026-11-20T10:00:00Z',
  expires_at: '2026-11-20T22:00:00Z'};
export const IDLE_CHAT = {chat_id: null, busy: false, pending_confirmation: null, progress: null, last: null,
  interrupted: false, messages_left: 20, messages_limit: 20};

/** The routes every signed-in page reads on load. */
export const signedIn: Handler = ({method, path}) => {
  if (method !== 'GET') return undefined;
  if (path === '/api/me') return json(ME);
  if (path === '/api/chat') return json(IDLE_CHAT);
  if (path === '/api/chat/history') return json({chats: []});
  return undefined;
};

export function fakeApi(...handlers: Handler[]) {
  const calls: Call[] = [];
  const fetch = vi.fn(async (input: RequestInfo | URL, init: RequestInit = {}) => {
    const url = new URL(String(input), 'http://localhost:5173');
    const call: Call = {
      method: (init.method ?? 'GET').toUpperCase(),
      path: url.pathname + url.search,
      headers: Object.fromEntries(Object.entries((init.headers ?? {}) as Record<string, string>)),
      body: typeof init.body === 'string' ? JSON.parse(init.body) : undefined,
    };
    calls.push(call);
    for (const handler of handlers) {
      const answer = handler(call);
      if (answer) return typeof answer === 'function' ? answer() : answer;
    }
    return apiError(404, 'not_found', 'Not found.');
  });
  vi.stubGlobal('fetch', fetch);
  return {
    calls,
    fetch,
    sent: (method: string, path: string) => calls.filter(c => c.method === method && c.path === path),
  };
}
