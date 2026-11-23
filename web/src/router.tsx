// A small path router: the address bar is the source of truth, so a reload or a shared link opens the same page.
// No dependency: the app has a handful of fixed routes.

import {createContext, useCallback, useContext, useEffect, useMemo, useState, type ReactNode} from 'react';

export type Route =
  | {page: 'chat'}
  | {page: 'history'; index: number}
  | {page: 'tasks'; taskId: string | null}
  | {page: 'memory'}
  | {page: 'notes'; name: string | null}
  | {page: 'todos'}
  | {page: 'usage'}
  | {page: 'account'};

export function parse(pathname: string): Route {
  const parts = pathname.split('/').filter(Boolean).map(p => {
    try {
      return decodeURIComponent(p);
    } catch {
      return p;
    }
  });
  const [first, second] = parts;
  switch (first) {
    case 'chat':
      if (second === 'history' && parts[2] != null && /^\d+$/.test(parts[2])) {
        return {page: 'history', index: Number(parts[2])};
      }
      return {page: 'chat'};
    case 'tasks':
      return {page: 'tasks', taskId: second ?? null};
    case 'memory':
      return {page: 'memory'};
    case 'notes':
      return {page: 'notes', name: second ?? null};
    case 'todos':
      return {page: 'todos'};
    case 'usage':
      return {page: 'usage'};
    case 'account':
      return {page: 'account'};
    default:
      return {page: 'chat'}; // "/" and anything unknown open the chat
  }
}

export function pathOf(route: Route): string {
  switch (route.page) {
    case 'chat':
      return '/chat';
    case 'history':
      return `/chat/history/${route.index}`;
    case 'tasks':
      return route.taskId ? `/tasks/${encodeURIComponent(route.taskId)}` : '/tasks';
    case 'notes':
      return route.name ? `/notes/${encodeURIComponent(route.name)}` : '/notes';
    default:
      return `/${route.page}`;
  }
}

interface RouterValue {
  route: Route;
  navigate: (route: Route, options?: {replace?: boolean}) => void;
}

const RouterContext = createContext<RouterValue | null>(null);

export function RouterProvider({children}: {children: ReactNode}) {
  const [pathname, setPathname] = useState(() => window.location.pathname);

  useEffect(() => {
    const onPop = () => setPathname(window.location.pathname);
    window.addEventListener('popstate', onPop);
    return () => window.removeEventListener('popstate', onPop);
  }, []);

  const navigate = useCallback((route: Route, options: {replace?: boolean} = {}) => {
    const path = pathOf(route);
    if (path !== window.location.pathname) {
      if (options.replace) window.history.replaceState(null, '', path);
      else window.history.pushState(null, '', path);
    }
    setPathname(path);
  }, []);

  const value = useMemo(() => ({route: parse(pathname), navigate}), [pathname, navigate]);
  return <RouterContext.Provider value={value}>{children}</RouterContext.Provider>;
}

export function useRouter(): RouterValue {
  const value = useContext(RouterContext);
  if (!value) throw new Error('useRouter outside RouterProvider');
  return value;
}
