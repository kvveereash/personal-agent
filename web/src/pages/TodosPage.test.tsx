import {screen, waitFor, within} from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import {describe, expect, it} from 'vitest';

import {fakeApi, json, signedIn, type Handler} from '../test/fakeApi';
import {renderApp} from '../test/render';

const todo = (id: number, title: string, done = false) =>
  ({id, title, done, created_at: '2026-12-07T08:00:00Z', completed_at: done ? '2026-12-07T09:00:00Z' : null});

function server() {
  let items = [todo(1, 'water the plants')];
  const handler: Handler = ({method, path, body}) => {
    if (method === 'GET' && path.startsWith('/api/todos')) return json({todos: items.filter(t => !t.done)});
    if (method === 'POST' && path === '/api/todos') {
      items = [...items, todo(2, (body as {title: string}).title)];
      return json(items[1], 201);
    }
    const done = path.match(/^\/api\/todos\/(\d+)\/complete$/);
    if (method === 'POST' && done) {
      items = items.map(t => (t.id === Number(done[1]) ? {...t, done: true} : t));
      return json(items[0]);
    }
    const gone = path.match(/^\/api\/todos\/(\d+)$/);
    if (method === 'DELETE' && gone) {
      items = items.filter(t => t.id !== Number(gone[1]));
      return new Response(null, {status: 204});
    }
    return undefined;
  };
  return fakeApi(handler, signedIn);
}

describe('the To-dos page', () => {
  it('adds what is typed and clears the box', async () => {
    const api = server();
    renderApp('/todos');
    const box = await screen.findByLabelText('New to-do');
    await userEvent.type(box, '  buy stamps  {Enter}');
    expect(await screen.findByText('buy stamps')).toBeInTheDocument();
    expect(api.sent('POST', '/api/todos')[0].body).toEqual({title: 'buy stamps'});
    await waitFor(() => expect(box).toHaveValue(''));
  });

  it('marks one done', async () => {
    const api = server();
    renderApp('/todos');
    await userEvent.click(await screen.findByRole('button', {name: 'Mark "water the plants" as done'}));
    await waitFor(() => expect(screen.queryByText('water the plants')).not.toBeInTheDocument());
    expect(api.sent('POST', '/api/todos/1/complete')).toHaveLength(1);
  });

  it('asks before deleting, and deletes only when told', async () => {
    const api = server();
    renderApp('/todos');
    await userEvent.click(await screen.findByRole('button', {name: 'Delete "water the plants"'}));
    const dialog = await screen.findByRole('alertdialog');
    expect(api.sent('DELETE', '/api/todos/1')).toHaveLength(0);
    await userEvent.click(within(dialog).getByRole('button', {name: 'Delete'}));
    await waitFor(() => expect(screen.queryByText('water the plants')).not.toBeInTheDocument());
    expect(api.sent('DELETE', '/api/todos/1')).toHaveLength(1);
  });
});
