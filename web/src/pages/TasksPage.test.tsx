import {screen, waitFor} from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import {describe, expect, it} from 'vitest';

import type {TaskAction, TaskDetail, TaskStatus, TaskStep} from '../api/types';
import {apiError, fakeApi, json, signedIn, type Handler} from '../test/fakeApi';
import {renderApp} from '../test/render';

const ID = 'task0001';
const FINGERPRINT = 'f'.repeat(64);

function step(position: number, description: string, status: string, extra: Partial<TaskStep> = {}): TaskStep {
  return {id: `s${position}`, ref_id: `r${position}`, position, description, purpose: null, capability: 'todos.add',
    status, confirm: 'task', confirmation: null, attempts: status === 'succeeded' ? 1 : 0, max_attempts: 2,
    effect: null, error_class: null, error_code: null, depends_on: [], started_at: null, finished_at: null,
    needs: null, ...extra};
}

function detail(status: TaskStatus, actions: TaskAction[], steps: TaskStep[], running = false): TaskDetail {
  return {task: {id: ID, objective: 'plan my day: read for 1 hour', status, outcome_code: null,
    template: 'plan_and_add', created_at: '2026-11-20T10:00:00Z', updated_at: `${status}-${steps.length}`,
    finished_at: null, verification: status === 'completed' ? 'verified' : null,
    approval_expires_at: status === 'ready' ? '2026-11-20T10:15:00Z' : null, tokens_used: 0, token_ceiling: 8000},
  running, actions, steps, approvals: [], resume_plan: []};
}

const PREVIEW = {task_id: ID, objective: 'plan my day: read for 1 hour', template: 'plan_and_add',
  status: 'awaiting_confirmation', fingerprint: FINGERPRINT, needs_task_approval: true, asks_separately: [],
  steps: [{position: 0, ref_id: 'add_1', name: 'Add a to-do: read for 1 hour', purpose: 'Add "read" to the list.',
    capability: 'todos.add', capability_name: 'Add a to-do', reads: 'your to-do list', writes: 'adds one to-do',
    web: false, external: 'none (stays on this computer)', confirm: 'task',
    confirm_note: 'covered by your approval of this task', depends_on: [], side_effects: 'adds one to-do once you approve',
    expected: 'a to-do'}], text: '**Task:** plan my day'};

const RESULTS = {id: ID, status: 'completed', outcome_code: 'completed', finished: true, report: 'Status: completed',
  verification: 'verified', checks: [{name: 'to-do "read" added', passed: true, detail: '#3 is on the list'}],
  steps: [{id: 's0', ref_id: 'r0', description: 'Add a to-do: read for 1 hour', status: 'succeeded',
    error_class: null, error_code: null, output: {saved: '#3 [ ] read for 1 hour'}}]};

/** The task's life on the server, moved on by the requests the page sends. */
function server(): {handler: Handler; state: {status: TaskStatus}} {
  const state: {status: TaskStatus} = {status: 'awaiting_confirmation'};
  let polls = 0;
  const handler: Handler = ({method, path, body}) => {
    const base = `/api/tasks/${ID}`;
    if (method === 'GET' && path === '/api/tasks') {
      return json({tasks: [detail(state.status, [], []).task], open: 1, max_open: 5});
    }
    if (method === 'GET' && path === base) {
      if (state.status === 'awaiting_confirmation') return json(detail(state.status, ['approve', 'reject', 'cancel'], []));
      if (state.status === 'ready') return json(detail('ready', ['execute', 'reject', 'cancel'], [step(0, 'Add a to-do: read for 1 hour', 'ready')]));
      if (state.status === 'running') return json(detail('running', ['cancel'], [step(0, 'Add a to-do: read for 1 hour', 'running')], true));
      return json(detail('completed', ['delete'], [step(0, 'Add a to-do: read for 1 hour', 'succeeded')]));
    }
    if (method === 'GET' && path === `${base}/preview`) return json(PREVIEW);
    if (method === 'GET' && path === `${base}/results`) return json({...RESULTS, status: state.status});
    if (method === 'GET' && path === `${base}/status`) {
      polls += 1;
      if (polls >= 1) state.status = 'completed'; // the run finishes by the first poll
      return json({id: ID, status: state.status, running: state.status === 'running', finished: state.status === 'completed',
        step_status: {}, actions: []});
    }
    if (method === 'POST' && path === `${base}/approve`) {
      if ((body as {fingerprint?: string})?.fingerprint !== FINGERPRINT) {
        return apiError(409, 'plan_changed', 'The plan changed since it was approved.');
      }
      state.status = 'ready';
      return json(detail('ready', ['execute'], []));
    }
    if (method === 'POST' && path === `${base}/execute`) {
      state.status = 'running';
      return json({id: ID, status: 'running', running: true}, 202);
    }
    return undefined;
  };
  return {handler, state};
}

describe('the task workflow', () => {
  it('previews, approves exactly the plan shown, runs, follows progress and shows the verification', async () => {
    const {handler} = server();
    const api_ = fakeApi(signedIn, handler);
    renderApp(`/tasks/${ID}`);
    expect(await screen.findByText('Nothing has run yet', {}, {timeout: 4000})).toBeInTheDocument();
    expect(screen.getByText('1. Add a to-do: read for 1 hour')).toBeInTheDocument();
    expect(screen.queryByRole('button', {name: 'Run it'})).not.toBeInTheDocument(); // not listed in actions yet

    await userEvent.click(screen.getByRole('button', {name: 'Approve'}));
    const approve = api_.sent('POST', `/api/tasks/${ID}/approve`);
    expect(approve).toHaveLength(1);
    expect(approve[0].body).toEqual({fingerprint: FINGERPRINT}); // the preview's fingerprint, nothing else
    expect(approve[0].headers['X-PA-CSRF']).toBe('1');

    await userEvent.click(await screen.findByRole('button', {name: 'Run it'}));
    expect(api_.sent('POST', `/api/tasks/${ID}/execute`)).toHaveLength(1);
    expect(await screen.findByText('Verified', {}, {timeout: 12000})).toBeInTheDocument();
    expect(screen.getByText('to-do "read" added')).toBeInTheDocument();
    expect(api_.sent('POST', `/api/tasks/${ID}/execute`)).toHaveLength(1); // polling reads; it never runs twice
  }, 20000);

  it('shows only the buttons the backend allows', async () => {
    fakeApi(signedIn, ({method, path}) => (method === 'GET' && path === `/api/tasks/${ID}`
      ? json(detail('completed', ['delete'], [step(0, 'Add a to-do', 'succeeded')]))
      : path.startsWith(`/api/tasks/${ID}/results`) ? json(RESULTS)
        : path === '/api/tasks' ? json({tasks: [], open: 0, max_open: 5}) : undefined));
    renderApp(`/tasks/${ID}`);
    expect(await screen.findByRole('button', {name: 'Delete record'})).toBeInTheDocument();
    for (const name of ['Approve', 'Reject', 'Run it', 'Resume', 'Cancel task']) {
      expect(screen.queryByRole('button', {name})).not.toBeInTheDocument();
    }
  });

  it("offers the person's decision for a step cut off with an unknown outcome", async () => {
    const api_ = fakeApi(signedIn, ({method, path}) => {
      if (method === 'GET' && path === `/api/tasks/${ID}`) {
        return json(detail('waiting', ['execute', 'cancel'], [step(0, 'Add a to-do: read', 'failed',
          {error_class: 'interrupted', effect: 'unknown', needs: 'decision'})]));
      }
      if (path === `/api/tasks/${ID}/results`) return json({...RESULTS, status: 'waiting', checks: []});
      if (path === '/api/tasks') return json({tasks: [], open: 1, max_open: 5});
      if (method === 'POST') return json(detail('waiting', ['execute', 'cancel'], []));
      return undefined;
    });
    renderApp(`/tasks/${ID}`);
    expect(await screen.findByText(/whether it finished can't be told/)).toBeInTheDocument();
    await userEvent.click(screen.getByRole('button', {name: 'Leave it'}));
    expect(api_.sent('POST', `/api/tasks/${ID}/steps/s0/give-up`)).toHaveLength(1);
    expect(screen.getByRole('button', {name: 'Resume'})).toBeInTheDocument();
  });

  it('plans a request with one submission token, and explains a request that is not a task', async () => {
    const api_ = fakeApi(signedIn, ({method, path}) => {
      if (path === '/api/tasks' && method === 'GET') return json({tasks: [], open: 0, max_open: 5});
      if (path === '/api/tasks' && method === 'POST') {
        return apiError(422, 'not_a_task', "That isn't a multi-step task I can plan yet, so ask it in the chat.");
      }
      return undefined;
    });
    renderApp('/tasks');
    await userEvent.type(await screen.findByLabelText('What should I do?'), 'what is the weather?');
    await userEvent.click(screen.getByRole('button', {name: 'Prepare the plan'}));
    expect(await screen.findByText("That isn't a task")).toBeInTheDocument();
    const [sent] = api_.sent('POST', '/api/tasks');
    expect(Object.keys(sent.body as object).sort()).toEqual(['client_token', 'request']);
    expect((sent.body as {client_token: string}).client_token).toMatch(/^[A-Za-z0-9_-]{8,64}$/);
  });

  it("says a task wasn't found, the same for another person's task as for none", async () => {
    fakeApi(signedIn, ({path}) => (path === `/api/tasks/${ID}` ? apiError(404, 'not_found', 'No such task.')
      : path === '/api/tasks' ? json({tasks: [], open: 0, max_open: 5}) : undefined));
    renderApp(`/tasks/${ID}`);
    expect(await screen.findByText('No such task.')).toBeInTheDocument();
    await waitFor(() => expect(screen.getByText('Not found')).toBeInTheDocument());
  });
});
