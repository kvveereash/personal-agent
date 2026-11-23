import {screen} from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import {describe, expect, it} from 'vitest';

import {IDLE_CHAT, apiError, fakeApi, json, signedIn, sse} from '../test/fakeApi';
import {renderApp} from '../test/render';

const REPLY = {kind: 'answer', text: 'Tea comes from **one plant**, Camellia sinensis.', route: 'chat',
  model: 'Qwen 3.8 27B on Groq', seconds: 1.4, notes: [], sources: [], facts: []};

async function type(text: string) {
  const box = await screen.findByRole('textbox');
  await userEvent.type(box, `${text}{Enter}`);
}

describe('the chat', () => {
  it('streams the status and the text, then shows the final reply and how it was made', async () => {
    const api_ = fakeApi(signedIn, ({method, path}) => (method === 'POST' && path === '/api/chat/messages'
      ? sse([['start', {chat_id: 'c1'}], ['status', {stage: 'Writing the reply...', model: 'Qwen'}],
        ['delta', {text: 'Tea comes from '}], ['delta', {text: 'one plant'}], ['done', REPLY]], {split: true})
      : undefined));
    renderApp('/chat');
    await type('tell me about tea');
    expect(await screen.findByText('one plant')).toBeInTheDocument(); // the final, Markdown-rendered text
    expect(screen.getByText('Qwen 3.8 27B on Groq')).toBeInTheDocument();
    expect(screen.getByText('1.4 s')).toBeInTheDocument();
    const sent = api_.sent('POST', '/api/chat/messages');
    expect(sent).toHaveLength(1);
    expect(sent[0].body).toEqual({text: 'tell me about tea'}); // the text, and nothing else
    expect(sent[0].headers['X-PA-CSRF']).toBe('1');
  });

  it("uses done's text over what was streamed (the engine may change it after streaming)", async () => {
    fakeApi(signedIn, ({method}) => (method === 'POST'
      ? sse([['delta', {text: 'I have added it to your calendar'}], ['done', {...REPLY, text: "I can't add calendar "
        + 'entries; nothing was saved.'}]]) : undefined));
    renderApp('/chat');
    await type('add lunch to my calendar');
    expect(await screen.findByText(/nothing was saved/)).toBeInTheDocument();
    expect(screen.queryByText(/added it to your calendar/)).not.toBeInTheDocument();
  });

  it('answers a question that is waiting', async () => {
    let release: () => void = () => undefined;
    const gate = new Promise<void>(resolve => (release = resolve));
    const api_ = fakeApi(signedIn, ({method, path}) => {
      if (method === 'POST' && path === '/api/chat/confirm') {
        release();
        return new Response(null, {status: 204});
      }
      if (method === 'POST' && path === '/api/chat/messages') {
        const encoder = new TextEncoder();
        const body = new ReadableStream<Uint8Array>({
          async start(controller) {
            controller.enqueue(encoder.encode('event: confirm\ndata: {"question":"Delete to-do #1?"}\n\n'));
            await gate; // the engine waits for the answer
            controller.enqueue(encoder.encode(`event: done\ndata: ${JSON.stringify({...REPLY, text: 'Deleted #1.'})}\n\n`));
            controller.close();
          },
        });
        return new Response(body, {headers: {'Content-Type': 'text/event-stream'}});
      }
      return undefined;
    });
    renderApp('/chat');
    await type('delete #1');
    expect(await screen.findByText('Delete to-do #1?')).toBeInTheDocument();
    await userEvent.click(screen.getByRole('button', {name: 'Yes, go ahead'}));
    expect(await screen.findByText('Deleted #1.')).toBeInTheDocument();
    const confirm = api_.sent('POST', '/api/chat/confirm');
    expect(confirm).toHaveLength(1);
    expect(confirm[0].body).toEqual({answer: true});
    expect(confirm[0].headers['X-PA-CSRF']).toBe('1');
  });

  it('after a dropped connection, waits for the saved reply and never sends the message again', async () => {
    let polls = 0;
    const api_ = fakeApi(({method, path}) => {
      if (method === 'GET' && path === '/api/chat') {
        polls += 1;
        // the first read is the page opening; then busy once, then finished with the reply kept for this client
        if (polls === 1) return json(IDLE_CHAT);
        if (polls === 2) return json({...IDLE_CHAT, busy: true, progress: {stage: 'Writing the reply...', text: 'Tea'}});
        return json({...IDLE_CHAT, last: {...REPLY, text: 'Recovered reply after the drop.'}, messages_left: 19});
      }
      if (method === 'POST' && path === '/api/chat/messages') {
        return sse([['start', {chat_id: 'c1'}], ['delta', {text: 'Tea'}], ['done', REPLY]], {cutAfter: 2});
      }
      return undefined;
    }, signedIn);
    renderApp('/chat');
    await type('tell me about tea');
    expect(await screen.findByText('Recovered reply after the drop.', {}, {timeout: 5000})).toBeInTheDocument();
    expect(api_.sent('POST', '/api/chat/messages')).toHaveLength(1);
  });

  it('says so when the server answering stopped mid-reply, and never sends the message again', async () => {
    let polls = 0;
    const api_ = fakeApi(({method, path}) => {
      if (method === 'GET' && path === '/api/chat') {
        polls += 1;
        if (polls === 1) return json(IDLE_CHAT);
        if (polls === 2) return json({...IDLE_CHAT, busy: true, progress: {stage: 'Writing the reply...', text: 'Te'}});
        return json({...IDLE_CHAT, busy: false, last: null, interrupted: true}); // W8d: its worker stopped
      }
      if (method === 'POST' && path === '/api/chat/messages') {
        return sse([['start', {chat_id: 'c1'}], ['delta', {text: 'Te'}], ['done', REPLY]], {cutAfter: 2});
      }
      return undefined;
    }, signedIn);
    renderApp('/chat');
    await type('tell me about tea');
    expect(await screen.findByText(/interrupted because the server answering it stopped/)).toBeInTheDocument();
    expect(api_.sent('POST', '/api/chat/messages')).toHaveLength(1);
  });

  it("shows a refusal in the backend's words (busy, a limit) and keeps the composer usable", async () => {
    fakeApi(signedIn, ({method}) => (method === 'POST'
      ? apiError(409, 'busy', 'Your previous message is still being answered. Wait for it, then send again.')
      : undefined));
    renderApp('/chat');
    await type('hello');
    expect(await screen.findByText(/still being answered/)).toBeInTheDocument();
    expect(screen.getByRole('textbox')).not.toHaveAttribute('aria-disabled', 'true');
  });

  it('opens an earlier chat read-only, from the sidebar', async () => {
    fakeApi(({method, path}) => (method === 'GET' && path === '/api/chat/history'
      ? json({chats: [[{role: 'user', text: 'what can you do?'}, {role: 'assistant', text: 'Plenty.', kind: 'answer'}]]})
      : undefined), signedIn);
    renderApp('/chat');
    await userEvent.click(await screen.findByText('what can you do?'));
    expect(await screen.findByText('Plenty.')).toBeInTheDocument();
    expect(screen.getByText('Saved chat · read only')).toBeInTheDocument();
    expect(window.location.pathname).toBe('/chat/history/0');
    expect(screen.queryByRole('textbox')).not.toBeInTheDocument(); // nothing can be sent into a saved chat
  });
});
