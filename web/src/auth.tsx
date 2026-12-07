// Who is signed in, as the backend says: GET /api/me on load. The session is an HttpOnly cookie this code can't read
// and never tries to; nothing about identity (no tenant id, no user id) is kept here beyond the name and email the
// backend shows. Signing in is a full-page visit to the backend's Google flow (/auth/login) or, where the demo is on,
// POST /auth/guest (the backend makes the temporary account; nothing is sent about who it should be). Signing out is
// the backend's POST /api/account/logout, which ends the session server-side and clears the cookie.

import {createContext, useCallback, useContext, useEffect, useMemo, useState, type ReactNode} from 'react';

import {ApiError, api, messageOf, setUnauthorizedHandler} from './api/client';
import type {Me} from './api/types';

export type AuthState =
  | {status: 'loading'}
  | {status: 'signed_in'; me: Me}
  | {status: 'signed_out'; reason: SignedOutReason | null};

export type SignedOutReason =
  | {kind: 'ended'} // the session expired or was ended elsewhere (a 401 mid-use)
  | {kind: 'signed_out'}
  | {kind: 'deleted'}
  | {kind: 'not_allowed'; message: string}
  | {kind: 'signin_failed'}
  | {kind: 'signin_refused'; code: string}
  | {kind: 'unavailable'; message: string};

interface AuthValue {
  state: AuthState;
  signIn: () => void;
  /** Start a temporary demo account and show the app; a refusal is shown on the sign-in screen. */
  tryDemo: () => Promise<void>;
  signOut: () => Promise<void>;
  /** After the account was deleted: the backend already ended the session. */
  forget: (reason: SignedOutReason) => void;
}

const AuthContext = createContext<AuthValue | null>(null);

/** What /auth/callback said when it sent the browser back: ?signin=failed or ?signin=refused&reason=<code>. */
export function signInOutcome(search: string): SignedOutReason | null {
  const params = new URLSearchParams(search);
  const signin = params.get('signin');
  if (signin === 'failed') return {kind: 'signin_failed'};
  if (signin === 'refused') {
    const code = params.get('reason') ?? '';
    return {kind: 'signin_refused', code: /^[a-z_]{1,40}$/.test(code) ? code : 'refused'};
  }
  return null;
}

export const LOGIN_PATH = '/auth/login';

export function AuthProvider({children}: {children: ReactNode}) {
  const [state, setState] = useState<AuthState>({status: 'loading'});

  useEffect(() => {
    const outcome = signInOutcome(window.location.search);
    if (outcome) window.history.replaceState(null, '', window.location.pathname); // shown once, not on reload
    let cancelled = false;
    api
      .get<Me>('/api/me')
      .then(me => !cancelled && setState({status: 'signed_in', me}))
      .catch((error: unknown) => {
        if (cancelled) return;
        if (error instanceof ApiError && error.status === 403 && error.code === 'not_allowed') {
          setState({status: 'signed_out', reason: {kind: 'not_allowed', message: error.message}});
        } else if (error instanceof ApiError && error.status === 401) {
          setState({status: 'signed_out', reason: outcome});
        } else {
          setState({status: 'signed_out', reason: {kind: 'unavailable', message: messageOf(error)}});
        }
      });
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    // any 401, from any page, means the session is over: show the sign-in screen
    setUnauthorizedHandler(() =>
      setState(current => (current.status === 'signed_in' ? {status: 'signed_out', reason: {kind: 'ended'}} : current)),
    );
    return () => setUnauthorizedHandler(null);
  }, []);

  const signIn = useCallback(() => {
    window.location.assign(LOGIN_PATH); // the backend's Google flow; it comes back to "/"
  }, []);

  const tryDemo = useCallback(async () => {
    try {
      await api.post('/auth/guest');
      const me = await api.get<Me>('/api/me');
      window.history.replaceState(null, '', '/');
      setState({status: 'signed_in', me});
    } catch (error) {
      setState({status: 'signed_out', reason: {kind: 'unavailable', message: messageOf(error)}});
    }
  }, []);

  const signOut = useCallback(async () => {
    try {
      await api.post('/api/account/logout');
    } finally {
      setState({status: 'signed_out', reason: {kind: 'signed_out'}});
    }
  }, []);

  const forget = useCallback((reason: SignedOutReason) => setState({status: 'signed_out', reason}), []);

  const value = useMemo(() => ({state, signIn, tryDemo, signOut, forget}), [state, signIn, tryDemo, signOut, forget]);
  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

export function useAuth(): AuthValue {
  const value = useContext(AuthContext);
  if (!value) throw new Error('useAuth outside AuthProvider');
  return value;
}

/** The signed-in person; only for components rendered inside the signed-in app. */
export function useMe(): Me {
  const {state} = useAuth();
  if (state.status !== 'signed_in') throw new Error('useMe while not signed in');
  return state.me;
}
