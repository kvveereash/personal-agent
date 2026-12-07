// The open chat, shared by every page (a reply keeps streaming while the person looks at Tasks).
//
// Sending: POST /api/chat/messages, read as SSE. The engine on the server decides everything (limits, refusals,
// confirmations); this only shows it. A message is never sent twice: when the stream breaks before "done" (a dropped
// connection, a sleeping laptop), the reply is still being finished and saved on the server, so the client asks
// GET /api/chat until it's ready and shows that, which is W4's own recovery path.

import {createContext, useCallback, useContext, useEffect, useMemo, useRef, useState, type ReactNode} from 'react';

import {ApiError, api, messageOf} from '../api/client';
import {streamMessage, type ChatEvent} from '../api/sse';
import type {ChatState, HistoryMessage, Reply} from '../api/types';

export const POLL_MS = 1000;
const RECOVER_LIMIT_MS = 10 * 60 * 1000; // a reply still not done after this is reported, not waited for

export type Turn =
  | {id: number; role: 'user'; text: string}
  | {
      id: number;
      role: 'assistant';
      status: 'streaming' | 'recovering' | 'done' | 'error';
      text: string;
      stage: string | null;
      reply: Reply | null;
      error: string | null;
      since: number; // when this page began waiting for it, for the time shown while it is written
    };

export interface ChatValue {
  turns: Turn[];
  busy: boolean;
  question: string | null;
  chatId: string | null;
  messagesLeft: number | null;
  messagesLimit: number | null;
  history: HistoryMessage[][];
  historyError: string | null;
  notice: string | null;
  send: (text: string) => Promise<void>;
  answer: (yes: boolean) => Promise<void>;
  newChat: () => Promise<void>;
  refreshHistory: () => Promise<void>;
  forgetChats: () => void;
}

const ChatContext = createContext<ChatValue | null>(null);

let nextId = 1;
const id = () => nextId++;

export function sleep(ms: number, signal: AbortSignal): Promise<void> {
  return new Promise(resolve => {
    const timer = setTimeout(resolve, ms);
    signal.addEventListener('abort', () => {
      clearTimeout(timer);
      resolve();
    });
  });
}

export function ChatProvider({children}: {children: ReactNode}) {
  const [turns, setTurns] = useState<Turn[]>([]);
  const [busy, setBusy] = useState(false);
  const [question, setQuestion] = useState<string | null>(null);
  const [chatId, setChatId] = useState<string | null>(null);
  const [quota, setQuota] = useState<{left: number | null; limit: number | null}>({left: null, limit: null});
  const [history, setHistory] = useState<HistoryMessage[][]>([]);
  const [historyError, setHistoryError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const alive = useRef(new AbortController());
  const sending = useRef(false);
  const interrupted = useRef(false);

  useEffect(() => {
    const controller = new AbortController();
    alive.current = controller;
    return () => controller.abort();
  }, []);

  const patchLast = useCallback((change: (turn: Extract<Turn, {role: 'assistant'}>) => Partial<Turn>) => {
    setTurns(current => {
      const last = current[current.length - 1];
      if (!last || last.role !== 'assistant') return current;
      return [...current.slice(0, -1), {...last, ...change(last)} as Turn];
    });
  }, []);

  const refreshHistory = useCallback(async () => {
    try {
      const body = await api.get<{chats: HistoryMessage[][]}>('/api/chat/history');
      setHistory(body.chats);
      setHistoryError(null);
    } catch (error) {
      setHistoryError(messageOf(error));
    }
  }, []);

  const applyState = useCallback((state: ChatState) => {
    setChatId(state.chat_id);
    setQuota({left: state.messages_left, limit: state.messages_limit});
    setQuestion(state.pending_confirmation);
  }, []);

  /** After a broken stream or a reload: wait for the server's reply instead of sending again. */
  const recover = useCallback(
    async (signal: AbortSignal): Promise<Reply | null> => {
      const started = Date.now();
      while (!signal.aborted && Date.now() - started < RECOVER_LIMIT_MS) {
        let state: ChatState;
        try {
          state = await api.get<ChatState>('/api/chat');
        } catch (error) {
          if (error instanceof ApiError && error.status === 401) return null;
          await sleep(POLL_MS, signal); // offline for a moment: keep waiting, never resend
          continue;
        }
        applyState(state);
        if (state.progress?.text) patchLast(() => ({text: state.progress?.text ?? '', stage: state.progress?.stage ?? null}));
        if (!state.busy) {
          if (state.interrupted && !state.last) interrupted.current = true; // the server answering stopped
          return state.last;
        }
        await sleep(POLL_MS, signal);
      }
      return null;
    },
    [applyState, patchLast],
  );

  // on load: the chat's state, a reply that was still being written before a reload, and the saved chats
  useEffect(() => {
    const signal = alive.current.signal;
    void refreshHistory();
    api
      .get<ChatState>('/api/chat')
      .then(async state => {
        applyState(state);
        if (!state.busy) return;
        setBusy(true);
        setTurns([{id: id(), role: 'assistant', status: 'recovering', text: state.progress?.text ?? '',
          stage: state.progress?.stage ?? null, reply: null, error: null, since: Date.now()}]);
        const reply = await recover(signal);
        finish(reply);
        setBusy(false);
      })
      .catch(() => undefined); // signed out or offline: the auth layer and the page show that
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const finish = useCallback(
    (reply: Reply | null) => {
      const cut = interrupted.current;
      interrupted.current = false;
      patchLast(() =>
        reply
          ? {status: 'done', reply, text: reply.text, stage: null}
          : {status: 'error', stage: null,
            error: cut
              ? 'The reply was interrupted because the server answering it stopped. Nothing was sent twice; '
                + 'please send your message again if it is not in your earlier chats.'
              : 'The reply could not be read. It may still have been saved: see your earlier chats.'},
      );
      setQuestion(null);
    },
    [patchLast],
  );

  const onEvent = useCallback(
    (event: ChatEvent) => {
      switch (event.type) {
        case 'start':
          setChatId(event.chat_id);
          break;
        case 'status':
          patchLast(() => ({stage: event.stage}));
          break;
        case 'delta':
          patchLast(turn => ({text: turn.text + event.text}));
          break;
        case 'replace':
          patchLast(() => ({text: event.text}));
          break;
        case 'confirm':
          setQuestion(event.question);
          break;
        case 'done':
          finish(event.reply); // done's text is the final one, whatever was streamed
          break;
      }
    },
    [finish, patchLast],
  );

  const send = useCallback(
    async (text: string) => {
      const message = text.trim();
      if (!message || sending.current) return;
      sending.current = true;
      setBusy(true);
      setNotice(null);
      setTurns(current => [
        ...current,
        {id: id(), role: 'user', text: message},
        {id: id(), role: 'assistant', status: 'streaming', text: '', stage: null, reply: null, error: null,
          since: Date.now()},
      ]);
      const signal = alive.current.signal;
      try {
        const end = await streamMessage(message, onEvent, signal);
        if (end === 'cut' && !signal.aborted) {
          patchLast(() => ({status: 'recovering'}));
          finish(await recover(signal));
        }
      } catch (error) {
        // refused before anything was sent (busy, a limit, signed out): shown as the backend said it
        patchLast(() => ({status: 'error', stage: null, error: messageOf(error)}));
      } finally {
        sending.current = false;
        setBusy(false);
        setQuestion(null);
        try {
          applyState(await api.get<ChatState>('/api/chat'));
        } catch {
          // the next action reports it
        }
        void refreshHistory();
      }
    },
    [applyState, finish, onEvent, patchLast, recover, refreshHistory],
  );

  const answer = useCallback(async (yes: boolean) => {
    try {
      await api.post('/api/chat/confirm', {answer: yes});
      setQuestion(null);
    } catch (error) {
      setQuestion(null);
      setNotice(messageOf(error)); // e.g. the question timed out (counted as no)
    }
  }, []);

  const newChat = useCallback(async () => {
    try {
      const body = await api.post<{chat_id: string}>('/api/chat/new');
      setChatId(body.chat_id);
      setTurns([]);
      setNotice(null);
      void refreshHistory();
    } catch (error) {
      setNotice(messageOf(error)); // 409 while a reply or a task is using the chat
    }
  }, [refreshHistory]);

  const forgetChats = useCallback(() => {
    setTurns([]);
    setHistory([]);
  }, []);

  const value = useMemo<ChatValue>(
    () => ({turns, busy, question, chatId, messagesLeft: quota.left, messagesLimit: quota.limit, history,
      historyError, notice, send, answer, newChat, refreshHistory, forgetChats}),
    [turns, busy, question, chatId, quota, history, historyError, notice, send, answer, newChat, refreshHistory,
      forgetChats],
  );
  return <ChatContext.Provider value={value}>{children}</ChatContext.Provider>;
}

export function useChat(): ChatValue {
  const value = useContext(ChatContext);
  if (!value) throw new Error('useChat outside ChatProvider');
  return value;
}

/** A saved chat's title in the sidebar: its first message, shortened. */
export function chatTitle(chat: HistoryMessage[]): string {
  const first = chat.find(m => m.role === 'user')?.text ?? chat[0]?.text ?? 'Chat';
  const line = first.replace(/\s+/g, ' ').trim();
  return line.length > 48 ? `${line.slice(0, 47)}…` : line;
}
