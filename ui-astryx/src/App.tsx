import Shell from './shell/page';
import HomePage from './pages/home/page';
import ChatPage from './pages/chat/page';
import TasksPage from './pages/tasks/page';
import MemoryPage from './pages/memory/page';
import {CloudApproval} from './CloudApproval';
import {StoreProvider, useStore} from './store';

function Views() {
  const {view} = useStore();
  return (
    <Shell>
      {view === 'home' && <HomePage />}
      {view === 'chat' && <ChatPage />}
      {view === 'tasks' && <TasksPage />}
      {view === 'memory' && <MemoryPage />}
      <CloudApproval />
    </Shell>
  );
}

export default function App() {
  return (
    <StoreProvider>
      <Views />
    </StoreProvider>
  );
}
