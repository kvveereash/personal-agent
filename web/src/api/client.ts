// The one way this client talks to the API: same origin, the HttpOnly session cookie sent by the browser (the client
// never reads it), the CSRF header on every write, and the backend's error envelope turned into an ApiError.
//
// No retries, ever: a refusal (a limit, a busy chat, a lapsed approval) is the backend's decision and is shown as it
// is. A 401 tells the auth layer the session is gone, so every page falls back to the sign-in screen at once.

export const CSRF_HEADER = 'X-PA-CSRF';
const WRITES = new Set(['POST', 'PUT', 'PATCH', 'DELETE']);

export class ApiError extends Error {
  readonly status: number;
  readonly code: string;

  constructor(status: number, code: string, message: string) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.code = code;
  }
}

// What a person reads when the backend gave no usable envelope (a proxy error page, a dropped connection). Never the
// raw response body: it could hold a server's own text.
export const GENERIC = {
  network: "The app can't be reached right now. Check your connection and try again.",
  server: 'Something went wrong on our side. Nothing was changed; please try again.',
};

let onUnauthorized: (() => void) | null = null;

/** The auth layer registers here; every 401 from any request signs the page out. */
export function setUnauthorizedHandler(handler: (() => void) | null): void {
  onUnauthorized = handler;
}

export function headersFor(method: string, hasBody: boolean): Record<string, string> {
  const headers: Record<string, string> = {Accept: 'application/json'};
  if (hasBody) headers['Content-Type'] = 'application/json';
  if (WRITES.has(method.toUpperCase())) headers[CSRF_HEADER] = '1';
  return headers;
}

/** The backend's {"error": {"code", "message"}}, or a fixed sentence when the body isn't one. */
export async function errorFrom(response: Response): Promise<ApiError> {
  let code = 'error';
  let message = GENERIC.server;
  try {
    const body: unknown = await response.json();
    const error = (body as {error?: {code?: unknown; message?: unknown}} | null)?.error;
    if (error && typeof error.code === 'string' && typeof error.message === 'string') {
      code = error.code;
      message = error.message;
    }
  } catch {
    // not JSON: keep the fixed sentence
  }
  const failure = new ApiError(response.status, code, message);
  if (response.status === 401) onUnauthorized?.();
  return failure;
}

export interface RequestOptions {
  body?: unknown;
  signal?: AbortSignal;
}

/** One request. Throws ApiError on any non-2xx answer or a network failure. */
export async function raw(method: string, path: string, options: RequestOptions = {}): Promise<Response> {
  const hasBody = options.body !== undefined;
  let response: Response;
  try {
    response = await fetch(path, {
      method,
      credentials: 'same-origin',
      headers: headersFor(method, hasBody),
      body: hasBody ? JSON.stringify(options.body) : undefined,
      signal: options.signal,
    });
  } catch (cause) {
    if ((cause as {name?: string})?.name === 'AbortError') throw cause;
    throw new ApiError(0, 'network', GENERIC.network);
  }
  if (!response.ok) throw await errorFrom(response);
  return response;
}

export async function request<T>(method: string, path: string, options: RequestOptions = {}): Promise<T> {
  const response = await raw(method, path, options);
  if (response.status === 204) return undefined as T;
  return (await response.json()) as T;
}

export const api = {
  get: <T,>(path: string, signal?: AbortSignal) => request<T>('GET', path, {signal}),
  post: <T,>(path: string, body?: unknown) => request<T>('POST', path, {body}),
  delete: <T,>(path: string, body?: unknown) => request<T>('DELETE', path, {body}),
};

/** A path segment from an id the backend gave (task ids, step ids, note names): always encoded. */
export function seg(value: string | number): string {
  return encodeURIComponent(String(value));
}

/** A new id for one submission, so sending it twice (a double click, a retry by the person) never makes two tasks. */
export function clientToken(): string {
  return crypto.randomUUID().replaceAll('-', '');
}

/** The person's own words for an error: the backend's message when it gave one. */
export function messageOf(error: unknown): string {
  if (error instanceof ApiError) return error.message;
  return GENERIC.server;
}
