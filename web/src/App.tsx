// The app: who is signed in decides everything. Signed out (or the session ended mid-use, any 401), the sign-in page;
// signed in, the shell with the page the address bar names.

import {Center} from '@astryxdesign/core/Center';
import {Spinner} from '@astryxdesign/core/Spinner';

import {AuthProvider, useAuth} from './auth';
import {ChatProvider} from './chat/ChatProvider';
import AccountPage from './pages/AccountPage';
import ChatPage from './pages/ChatPage';
import LoginPage from './pages/LoginPage';
import MemoryPage from './pages/MemoryPage';
import NotesPage from './pages/NotesPage';
import TasksPage from './pages/TasksPage';
import TodosPage from './pages/TodosPage';
import UsagePage from './pages/UsagePage';
import {RouterProvider, useRouter} from './router';
import Shell from './shell/Shell';

function Pages() {
  const {route} = useRouter();
  switch (route.page) {
    case 'chat':
      return <ChatPage historyIndex={null} />;
    case 'history':
      return <ChatPage historyIndex={route.index} />;
    case 'tasks':
      return <TasksPage taskId={route.taskId} />;
    case 'memory':
      return <MemoryPage />;
    case 'notes':
      return <NotesPage name={route.name} />;
    case 'todos':
      return <TodosPage />;
    case 'usage':
      return <UsagePage />;
    case 'account':
      return <AccountPage />;
  }
}

function Gate() {
  const {state} = useAuth();
  if (state.status === 'loading') {
    return (
      <Center axis="both" height="100%">
        <Spinner size="lg" aria-label="Checking your sign-in" />
      </Center>
    );
  }
  if (state.status === 'signed_out') return <LoginPage reason={state.reason} />;
  return (
    <ChatProvider key={state.me.email}>
      <Shell>
        <Pages />
      </Shell>
    </ChatProvider>
  );
}

export default function App() {
  return (
    <RouterProvider>
      <AuthProvider>
        <Gate />
      </AuthProvider>
    </RouterProvider>
  );
}
