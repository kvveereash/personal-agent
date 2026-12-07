import {act, screen, waitFor} from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import {describe, expect, it, vi} from 'vitest';

import {api} from './api/client';
import {signInOutcome} from './auth';
import {apiError, fakeApi, json, signedIn} from './test/fakeApi';
import {renderApp} from './test/render';

const signedOut = () => apiError(401, 'not_signed_in', 'Please sign in to continue.');

describe('signing in and routing', () => {
  it('shows the sign-in page when nobody is signed in, whatever the address', async () => {
    fakeApi(({path}) => (path === '/api/me' ? signedOut() : undefined));
    renderApp('/account');
    expect(await screen.findByRole('button', {name: 'Sign in with Google'})).toBeInTheDocument();
    expect(screen.queryByRole('button', {name: 'Try Demo'})).not.toBeInTheDocument(); // no /auth/options: demo off
    expect(screen.queryByText('Delete my account')).not.toBeInTheDocument();
  });

  it("starts the backend's Google flow, and nothing else, from the button", async () => {
    fakeApi(({path}) => (path === '/api/me' ? signedOut() : undefined));
    const assign = vi.fn();
    vi.stubGlobal('location', {...window.location, assign, search: '', pathname: '/'});
    renderApp('/');
    await userEvent.click(await screen.findByRole('button', {name: 'Sign in with Google'}));
    expect(assign).toHaveBeenCalledWith('/auth/login');
  });

  it("explains a refused sign-in from the callback's reason code, and only a known code's words", async () => {
    fakeApi(({path}) => (path === '/api/me' ? signedOut() : undefined));
    renderApp('/?signin=refused&reason=not_allowed');
    expect(await screen.findByText(/isn't on the list of people/)).toBeInTheDocument();
    expect(window.location.search).toBe(''); // shown once, not again on reload
    expect(signInOutcome('?signin=refused&reason=<script>')).toEqual({kind: 'signin_refused', code: 'refused'});
    expect(signInOutcome('?signin=failed')).toEqual({kind: 'signin_failed'});
  });

  it("shows the allowlist's refusal when the account isn't allowed", async () => {
    fakeApi(({path}) => (path === '/api/me'
      ? apiError(403, 'not_allowed', "This account isn't on the list of people who can use this app.") : undefined));
    renderApp('/');
    expect(await screen.findByText(/isn't on the list of people/)).toBeInTheDocument();
  });

  it('opens the page the address names once signed in, with the person from /api/me', async () => {
    fakeApi(signedIn, ({path}) => (path === '/api/todos?include_done=false'
      ? json({todos: [{id: 1, title: 'water the plants', done: false, created_at: '2026-11-20T10:00:00Z',
        completed_at: null}]}) : undefined));
    renderApp('/todos');
    expect(await screen.findByText('water the plants')).toBeInTheDocument();
    expect(screen.getAllByText('Alice Test').length).toBeGreaterThan(0);
  });

  it('goes back to the sign-in page the moment any request says the session is over', async () => {
    fakeApi(signedIn, ({path}) => (path === '/api/usage' ? signedOut() : undefined));
    renderApp('/chat');
    await screen.findByText('A new chat');
    await act(async () => {
      await api.get('/api/usage').catch(() => undefined);
    });
    await waitFor(() => expect(screen.getByText('Your session has ended. Please sign in again.')).toBeInTheDocument());
  });

  it('signs out through the backend, with the CSRF header', async () => {
    const api_ = fakeApi(signedIn, ({method, path}) => (method === 'POST' && path === '/api/account/logout'
      ? new Response(null, {status: 204}) : undefined));
    renderApp('/chat');
    await userEvent.click(await screen.findByText('Sign out'));
    expect(await screen.findByText('You are signed out.')).toBeInTheDocument();
    expect(api_.sent('POST', '/api/account/logout')[0].headers['X-PA-CSRF']).toBe('1');
  });
});
