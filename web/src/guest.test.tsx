import {act, cleanup, screen, waitFor, within} from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import {describe, expect, it, vi} from 'vitest';

import {lifetime} from './pages/LoginPage';
import {apiError, fakeApi, json, ME, signedIn, sse, type Handler} from './test/fakeApi';
import {renderApp} from './test/render';

const GUEST = {...ME, display_name: 'Demo guest', email: '', guest: true};
const options = (google: boolean): Handler => ({path}) =>
  path === '/auth/options' ? json({google, guest: true, guest_minutes: 120}) : undefined;

/** Signed out until POST /auth/guest succeeds, then signed in as a guest. */
function demo(start: () => Response = () => json({guest: true, expires_at: GUEST.expires_at}, 201)): Handler {
  let started = false;
  return ({method, path}) => {
    if (method === 'POST' && path === '/auth/guest') {
      const answer = start();
      started = answer.ok;
      return answer;
    }
    if (path === '/api/me') return started ? json(GUEST) : apiError(401, 'not_signed_in', 'Please sign in to continue.');
    return undefined;
  };
}

describe('the temporary demo', () => {
  it('offers Google sign-in and Try Demo side by side', async () => {
    fakeApi(options(true), demo());
    renderApp('/');
    expect(await screen.findByRole('button', {name: 'Sign in with Google'})).toBeInTheDocument();
    expect(screen.getByRole('button', {name: 'Try Demo'})).toBeInTheDocument();
    expect(screen.getByText(/removed after 2 hours/)).toBeInTheDocument();
    expect(screen.getByText(/Don't enter personal information/)).toBeInTheDocument();
  });

  it('offers only the demo where Google sign-in is not set up', async () => {
    fakeApi(options(false), demo());
    renderApp('/');
    expect(await screen.findByRole('button', {name: 'Try Demo'})).toBeInTheDocument();
    expect(screen.queryByRole('button', {name: 'Sign in with Google'})).not.toBeInTheDocument();
  });

  it('starts a demo with the CSRF header and nothing about who, then says it is temporary', async () => {
    const api = fakeApi(options(true), demo(), signedIn);
    renderApp('/');
    await userEvent.click(await screen.findByRole('button', {name: 'Try Demo'}));
    expect(await screen.findByText('Temporary demo account')).toBeInTheDocument();
    expect(screen.getAllByText('Demo guest').length).toBeGreaterThan(0);
    const [sent] = api.sent('POST', '/auth/guest');
    expect(sent.headers['X-PA-CSRF']).toBe('1');
    expect(sent.body).toBeUndefined();
  });

  it("shows why a demo couldn't start", async () => {
    fakeApi(options(true), demo(() => apiError(429, 'demo_full', 'The demo has as many visitors as it can take.')));
    renderApp('/');
    await userEvent.click(await screen.findByRole('button', {name: 'Try Demo'}));
    expect(await screen.findByText('The demo has as many visitors as it can take.')).toBeInTheDocument();
    expect(screen.queryByText('Temporary demo account')).not.toBeInTheDocument();
  });

  it('shows no demo notice to a signed-in person', async () => {
    fakeApi(signedIn);
    renderApp('/chat');
    await screen.findByText('A new chat');
    expect(screen.queryByText('Temporary demo account')).not.toBeInTheDocument();
  });

  it('offers a guest no download or deletion of the account', async () => {
    const account = {...GUEST, model: 'Qwen 3.8 27B', provider: 'Groq', where: 'Runs in the cloud',
      data_location: 'Kept under your account.', memory_facts: 0, history_messages: 0,
      storage: {memory_facts: 0, history_messages: 0, todos_open: 3, todos_done: 1, notes: 2, tasks: 0, tasks_open: 0}};
    const guestSignedIn: Handler = ({method, path}) => {
      if (method !== 'GET') return undefined;
      if (path === '/api/me') return json(GUEST);
      if (path === '/api/account') return json(account);
      if (path === '/api/account/sessions') {
        return json({current: {signed_in_at: GUEST.signed_in_at, expires_at: GUEST.expires_at,
          provider: 'the temporary demo', ends_on_sign_out: true}, others_listed: false, others_can_be_ended: false,
          note: 'A note about Google.'});
      }
      return undefined;
    };
    fakeApi(guestSignedIn, signedIn);
    renderApp('/account');
    expect(await screen.findByText(/for signed-in people only/)).toBeInTheDocument();
    await waitFor(() => expect(screen.getAllByRole('button', {name: 'Sign out'}).length).toBeGreaterThan(0));
    expect(screen.queryByRole('button', {name: 'Delete my account'})).not.toBeInTheDocument();
    expect(screen.queryByRole('button', {name: 'Delete my chat history'})).not.toBeInTheDocument();
    expect(screen.queryByText('Download my data (zip)')).not.toBeInTheDocument();
    expect(screen.queryByText('A note about Google.')).not.toBeInTheDocument();
  });

  it('says where messages are processed: Groq, or a model on the demo\'s own computer', async () => {
    fakeApi(options(true), demo());
    renderApp('/');
    expect(await screen.findByText(/answered by Groq in the cloud/)).toBeInTheDocument();
  });

  it('with a local model, names no cloud on the way in or inside', async () => {
    const local: Handler = ({path}) =>
      path === '/auth/options' ? json({google: true, guest: true, guest_minutes: 120, local_model: true}) : undefined;
    const signedInLocal: Handler = ({path}) => (path === '/api/me' ? json({...ME, local_model: true}) : undefined);
    fakeApi(local, demo());
    renderApp('/');
    expect(await screen.findByText(/answered by a model on the demo's own computer/)).toBeInTheDocument();
    cleanup();
    fakeApi(signedInLocal, signedIn);
    renderApp('/chat');
    expect(await screen.findByText('Ollama · Local')).toBeInTheDocument();
    expect(screen.getByText(/Ollama on the demo's own computer/)).toBeInTheDocument();
    expect(screen.queryByText(/Groq/)).not.toBeInTheDocument();
  });

  const asGuest: Handler = ({path}) => (path === '/api/me' ? json({...GUEST, local_model: true}) : undefined);
  const answered = (kind: string, text: string): Handler => ({method, path}) =>
    method === 'POST' && path === '/api/chat/messages'
      ? sse([['start', {chat_id: 'c1'}], ['status', {stage: 'Handling your request...'}], ['done', {kind, text,
        route: 'code', model: '', seconds: 0.1, notes: [], sources: [], facts: []}]])
      : undefined;

  it('offers examples to a guest, sends the one picked, then keeps shortcuts above the box', async () => {
    const api = fakeApi(asGuest, answered('answer', 'Added #5 [ ] buy stamps'), signedIn);
    renderApp('/chat');
    await userEvent.click(await screen.findByRole('button', {name: 'Add buy stamps to my to-do list'}));
    expect(await screen.findByText(/buy stamps$/, {selector: 'li, p, span, div'})).toBeInTheDocument();
    expect(api.sent('POST', '/api/chat/messages')[0].body).toEqual({text: 'Add buy stamps to my to-do list'});
    const shortcuts = screen.getByRole('group', {name: 'Shortcuts'});
    await userEvent.click(within(shortcuts).getByRole('button', {name: 'My to-dos'}));
    await waitFor(() => expect(api.sent('POST', '/api/chat/messages')).toHaveLength(2));
    expect(api.sent('POST', '/api/chat/messages')[1].body).toEqual({text: 'Show my to-dos'});
  });

  it('puts the opening words of a shortcut in the box and sends nothing', async () => {
    const api = fakeApi(asGuest, answered('answer', 'Done.'), signedIn);
    renderApp('/chat');
    await userEvent.click(await screen.findByRole('button', {name: 'Add buy stamps to my to-do list'}));
    await userEvent.click(await screen.findByRole('button', {name: 'Add to-do'}));
    expect(screen.getByRole('textbox')).toHaveTextContent('Add to my list:');
    expect(api.sent('POST', '/api/chat/messages')).toHaveLength(1);
  });

  it('puts a refused message back in the box to send again when the guest likes', async () => {
    const busy: Handler = ({method, path}) => (method === 'POST' && path === '/api/chat/messages'
      ? apiError(503, 'busy', 'The app is busy with other people\'s chats right now.') : undefined);
    const api = fakeApi(asGuest, busy, signedIn);
    renderApp('/chat');
    await userEvent.type(await screen.findByRole('textbox'), 'what is a to-do list for?{Enter}');
    await userEvent.click(await screen.findByRole('button', {name: 'Edit and send again'}));
    expect(screen.getByRole('textbox')).toHaveTextContent('what is a to-do list for?');
    expect(api.sent('POST', '/api/chat/messages')).toHaveLength(1);
  });

  it('says how long it has waited and what to expect while the model works', async () => {
    vi.useFakeTimers({shouldAdvanceTime: true});
    try {
      const slow: Handler = ({method, path}) => {
        if (method !== 'POST' || path !== '/api/chat/messages') return undefined;
        const body = new ReadableStream<Uint8Array>({start(controller) {
          controller.enqueue(new TextEncoder().encode('event: status\ndata: {"stage":"Thinking..."}\n\n'));
        }});
        return new Response(body, {headers: {'Content-Type': 'text/event-stream'}});
      };
      fakeApi(asGuest, slow, signedIn);
      renderApp('/chat');
      await userEvent.type(await screen.findByRole('textbox'), 'hello{Enter}', {advanceTimers: vi.advanceTimersByTime});
      expect(await screen.findByText('Thinking...')).toBeInTheDocument();
      expect(screen.queryByText(/small model on the demo's own computer/)).not.toBeInTheDocument();
      await act(async () => vi.advanceTimersByTimeAsync(6000));
      expect(screen.getByText(/small model on the demo's own computer/)).toBeInTheDocument();
      expect(screen.getByText(/^\d+ s$/)).toBeInTheDocument();
    } finally {
      vi.useRealTimers();
    }
  });

  it('tells a guest waiting on the free cloud server that it may be starting up', async () => {
    vi.useFakeTimers({shouldAdvanceTime: true});
    try {
      const slow: Handler = ({method, path}) => {
        if (method !== 'POST' || path !== '/api/chat/messages') return undefined;
        const body = new ReadableStream<Uint8Array>({start(controller) {
          controller.enqueue(new TextEncoder().encode('event: status\ndata: {"stage":"Thinking..."}\n\n'));
        }});
        return new Response(body, {headers: {'Content-Type': 'text/event-stream'}});
      };
      fakeApi(({path}) => (path === '/api/me' ? json(GUEST) : undefined), slow, signedIn);
      renderApp('/chat');
      await userEvent.type(await screen.findByRole('textbox'), 'hello{Enter}', {advanceTimers: vi.advanceTimersByTime});
      expect(await screen.findByText('Thinking...')).toBeInTheDocument();
      await act(async () => vi.advanceTimersByTimeAsync(8000));
      expect(screen.queryByText(/free server that sleeps/)).not.toBeInTheDocument();
      await act(async () => vi.advanceTimersByTimeAsync(10000));
      expect(screen.getByText(/free server that sleeps.*still starting up/)).toBeInTheDocument();
    } finally {
      vi.useRealTimers();
    }
  });

  it('says on the first page that the free server sleeps', async () => {
    fakeApi(options(true), demo());
    renderApp('/');
    expect(await screen.findByText(/sleeps when nobody is using it, so the first reply/)).toBeInTheDocument();
  });

  it('tells a guest on Groq that questions go to the cloud, never to this computer', async () => {
    fakeApi(({path}) => (path === '/api/me' ? json(GUEST) : undefined), signedIn);
    renderApp('/chat');
    expect(await screen.findByText(/sent to a model on Groq in the cloud/)).toBeInTheDocument();
    expect(screen.queryByText(/demo's own computer/)).not.toBeInTheDocument();
  });

  it('shows a signed-in person no examples or shortcuts', async () => {
    fakeApi(answered('answer', 'Hello.'), signedIn);
    renderApp('/chat');
    await screen.findByText('A new chat');
    await userEvent.type(screen.getByRole('textbox'), 'hi{Enter}');
    await screen.findByText('Hello.');
    expect(screen.queryByRole('group', {name: 'Shortcuts'})).not.toBeInTheDocument();
    expect(screen.queryByRole('button', {name: 'Edit and send again'})).not.toBeInTheDocument();
  });

  it('words the lifetime plainly', () => {
    expect([lifetime(60), lifetime(120), lifetime(90)]).toEqual(['an hour', '2 hours', '90 minutes']);
  });
});
