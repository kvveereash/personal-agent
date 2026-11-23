import {describe, expect, it, vi} from 'vitest';

import {ApiError, GENERIC, api, clientToken, headersFor, setUnauthorizedHandler} from './client';
import {apiError, fakeApi, json} from '../test/fakeApi';

async function failure(request: Promise<unknown>): Promise<ApiError> {
  try {
    await request;
  } catch (error) {
    return error as ApiError;
  }
  throw new Error('the request did not fail');
}

describe('the API client', () => {
  it('sends the CSRF header on every write and never on a read', () => {
    for (const method of ['POST', 'PUT', 'PATCH', 'DELETE']) expect(headersFor(method, true)['X-PA-CSRF']).toBe('1');
    expect(headersFor('GET', false)['X-PA-CSRF']).toBeUndefined();
  });

  it('sends cookies same-origin only, with JSON bodies, and no identity of its own', async () => {
    const api_ = fakeApi(({method}) => (method === 'POST' ? json({ok: true}) : undefined));
    await api.post('/api/tasks', {request: 'plan my day: read for 1 hour', client_token: 'abcdefgh'});
    const [, init] = api_.fetch.mock.calls[0];
    expect(init?.credentials).toBe('same-origin');
    expect(api_.calls[0].headers).toMatchObject({'Content-Type': 'application/json', 'X-PA-CSRF': '1'});
    const sent = JSON.stringify(api_.calls[0]);
    expect(sent).not.toMatch(/tenant|owner|user_id/i);
  });

  it("turns the backend's error envelope into an ApiError with its status, code and message", async () => {
    fakeApi(() => apiError(409, 'already_running', 'This task is already running.'));
    const error = await failure(api.post('/api/tasks/t1/execute'));
    expect(error).toBeInstanceOf(ApiError);
    expect([error.status, error.code, error.message]).toEqual([409, 'already_running', 'This task is already running.']);
  });

  it("never shows a body that isn't the envelope (a proxy page, a stack trace)", async () => {
    fakeApi(() => new Response('<html>Traceback: psycopg.OperationalError at db.internal</html>', {status: 502}));
    const error = await failure(api.get('/api/todos'));
    expect(error.message).toBe(GENERIC.server);
    expect(error.message).not.toMatch(/Traceback|psycopg|db\.internal/);
  });

  it('reports a network failure in plain words, and tries only once', async () => {
    const api_ = fakeApi(() => {
      throw new TypeError('Failed to fetch');
    });
    const error = await failure(api.get('/api/usage'));
    expect([error.code, error.message]).toEqual(['network', GENERIC.network]);
    expect(api_.fetch).toHaveBeenCalledTimes(1);
  });

  it('tells the auth layer about every 401, and never retries a refusal', async () => {
    const onUnauthorized = vi.fn();
    setUnauthorizedHandler(onUnauthorized);
    const api_ = fakeApi(() => apiError(401, 'not_signed_in', 'Please sign in to continue.'));
    await api.get('/api/memory').catch(() => undefined);
    expect(onUnauthorized).toHaveBeenCalledTimes(1);
    expect(api_.fetch).toHaveBeenCalledTimes(1);
    setUnauthorizedHandler(null);
  });

  it('makes a new submission token each time, in the shape the API accepts', () => {
    const a = clientToken();
    expect(a).toMatch(/^[A-Za-z0-9_-]{8,64}$/);
    expect(clientToken()).not.toBe(a);
  });
});
