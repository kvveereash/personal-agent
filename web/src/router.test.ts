import {describe, expect, it} from 'vitest';

import {parse, pathOf, type Route} from './router';

describe('routes', () => {
  it('round-trips every page through its address', () => {
    const routes: Route[] = [{page: 'chat'}, {page: 'history', index: 3}, {page: 'tasks', taskId: null},
      {page: 'tasks', taskId: 'abc123'}, {page: 'memory'}, {page: 'notes', name: null},
      {page: 'notes', name: 'trip plans/2026'}, {page: 'todos'}, {page: 'usage'}, {page: 'account'}];
    for (const route of routes) expect(parse(pathOf(route))).toEqual(route);
  });

  it('opens the chat for "/" and for anything unknown', () => {
    for (const path of ['/', '/nowhere', '/chat/history/not-a-number', '/%E0%A4%A']) {
      expect(parse(path)).toEqual({page: 'chat'});
    }
  });

  it('encodes ids and names, so a path segment can never be broken out of', () => {
    expect(pathOf({page: 'tasks', taskId: '../account'})).toBe('/tasks/..%2Faccount');
    expect(pathOf({page: 'notes', name: 'a/b?c'})).toBe('/notes/a%2Fb%3Fc');
  });
});
