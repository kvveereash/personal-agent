import {screen, within} from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import {describe, expect, it} from 'vitest';

import {ME, apiError, fakeApi, json, signedIn, type Handler} from '../test/fakeApi';
import {renderApp} from '../test/render';
import {FORGET_PENDING} from './MemoryPage';

const ACCOUNT = {...ME, model: 'Qwen 3.8 27B', provider: 'Groq', where: 'Runs in the cloud',
  data_location: 'Kept under your account.', memory_facts: 2, history_messages: 4,
  storage: {memory_facts: 2, history_messages: 4, todos_open: 1, todos_done: 1, notes: 1, tasks: 1, tasks_open: 0}};
const SESSIONS = {current: {signed_in_at: ME.signed_in_at, expires_at: ME.expires_at, provider: 'accounts.google.com',
  ends_on_sign_out: true}, others_listed: false, others_can_be_ended: false,
note: "Other devices' sign-ins can't be listed or ended from here."};

const account: Handler = ({method, path}) => {
  if (method === 'GET' && path === '/api/account') return json(ACCOUNT);
  if (method === 'GET' && path === '/api/account/sessions') return json(SESSIONS);
  return undefined;
};

describe('the account page', () => {
  it("shows the person's own summary, the export link and what sessions can't do", async () => {
    fakeApi(signedIn, account);
    renderApp('/account');
    expect(await screen.findByText(/2 saved facts · 4 chat messages · 1 open to-do · 1 note · 1 task/)).toBeInTheDocument();
    expect(screen.getByText('Download my data (zip)').closest('a')).toHaveAttribute('href', '/api/account/export');
    expect(screen.getByText(/can't be listed or ended from here/)).toBeInTheDocument();
    expect(screen.getByText('Not available yet')).toBeInTheDocument(); // settings: pending, not faked
  });

  it('deletes the account only after DELETE is typed, then shows the sign-in page', async () => {
    const api_ = fakeApi(signedIn, account, ({method, path}) => (method === 'DELETE' && path === '/api/account'
      ? new Response(null, {status: 204}) : undefined));
    renderApp('/account');
    await userEvent.click(await screen.findByRole('button', {name: 'Delete my account'}));
    const dialog = await screen.findByRole('dialog');
    const confirm = within(dialog).getByRole('button', {name: 'Delete my account'});
    expect(confirm).toHaveAttribute('aria-disabled', 'true');
    await userEvent.type(within(dialog).getByLabelText('Type DELETE to confirm'), 'delete');
    expect(confirm).toHaveAttribute('aria-disabled', 'true'); // exactly the word, as the API requires
    await userEvent.clear(within(dialog).getByLabelText('Type DELETE to confirm'));
    await userEvent.type(within(dialog).getByLabelText('Type DELETE to confirm'), 'DELETE');
    await userEvent.click(confirm);
    expect(await screen.findByText(/Your account and everything kept under it have been deleted/)).toBeInTheDocument();
    const sent = api_.sent('DELETE', '/api/account');
    expect(sent).toHaveLength(1);
    expect(sent[0].body).toEqual({confirm: 'DELETE'});
    expect(sent[0].headers['X-PA-CSRF']).toBe('1');
  });

  it('keeps the account and shows why when the deletion is refused (a task is running)', async () => {
    fakeApi(signedIn, account, ({method, path}) => (method === 'DELETE' && path === '/api/account'
      ? apiError(409, 'busy', 'One of your tasks is already running. Wait for it to finish, or cancel it.')
      : undefined));
    renderApp('/account');
    await userEvent.click(await screen.findByRole('button', {name: 'Delete my account'}));
    const dialog = await screen.findByRole('dialog');
    await userEvent.type(within(dialog).getByLabelText('Type DELETE to confirm'), 'DELETE');
    await userEvent.click(within(dialog).getByRole('button', {name: 'Delete my account'}));
    expect(await screen.findByText(/One of your tasks is already running/)).toBeInTheDocument();
    expect(screen.queryByRole('button', {name: 'Continue with Google'})).not.toBeInTheDocument();
  });

  it('clears the chat history after its own confirmation', async () => {
    const api_ = fakeApi(signedIn, account, ({method, path}) => (method === 'DELETE' && path === '/api/account/chats'
      ? json({deleted_messages: 4}) : undefined));
    renderApp('/account');
    await userEvent.click(await screen.findByRole('button', {name: 'Delete my chat history'}));
    await userEvent.click(await screen.findByRole('button', {name: 'Delete my history'}));
    expect(await screen.findByText('Deleted 4 chat messages.')).toBeInTheDocument();
    expect(api_.sent('DELETE', '/api/account/chats')[0].body).toEqual({confirm: 'DELETE'});
  });
});

describe('features the API does not have yet', () => {
  it('shows forgetting a memory as unavailable, and sends nothing', async () => {
    const api_ = fakeApi(signedIn, ({path}) => (path === '/api/memory' ? json({facts: [{id: 7, content: 'likes green tea',
      category: 'preference', source: 'user request', created_at: '2026-11-20T10:00:00Z', updated_at: ''}], total: 1})
      : undefined));
    renderApp('/memory');
    const forget = await screen.findByRole('button', {name: 'Forget #7 (not available yet)'});
    expect(forget).toHaveAttribute('aria-disabled', 'true');
    expect(FORGET_PENDING).toMatch(/isn't available yet/);
    await userEvent.click(forget).catch(() => undefined);
    expect(api_.calls.filter(c => c.method !== 'GET')).toEqual([]);
  });
});
