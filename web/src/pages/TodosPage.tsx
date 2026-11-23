// To-dos: the person's list (GET /api/todos). Adding, completing and deleting go through the chat, where the engine
// checks and confirms them (a delete asks first); this page shows the list.

import {useState} from 'react';
import {Text} from '@astryxdesign/core/Text';
import {CheckboxInput} from '@astryxdesign/core/CheckboxInput';
import {EmptyState} from '@astryxdesign/core/EmptyState';
import {Icon} from '@astryxdesign/core/Icon';
import {List, ListItem} from '@astryxdesign/core/List';
import {CheckCircleIcon} from '@heroicons/react/24/outline';

import {api} from '../api/client';
import type {Todo} from '../api/types';
import {ErrorState, Loading, Page, useResource, when} from '../components/kit';

export default function TodosPage() {
  const [showDone, setShowDone] = useState(false);
  const todos = useResource<{todos: Todo[]}>(
    signal => api.get(`/api/todos?include_done=${showDone ? 'true' : 'false'}`, signal), showDone);
  const list = todos.data?.todos ?? [];
  const open = list.filter(t => !t.done).length;

  return (
    <Page
      title="To-dos"
      width={760}
      description={'To add, complete or delete one, ask in the chat: "add a to-do called water the plants", '
        + '"mark #2 as done", "delete #3".'}
      actions={<CheckboxInput label="Show done" value={showDone} onChange={setShowDone} />}>
      {todos.loading && !todos.data ? (
        <Loading label="Loading your to-dos" />
      ) : todos.error ? (
        <ErrorState error={todos.error} onRetry={() => void todos.reload()} />
      ) : list.length === 0 ? (
        <EmptyState icon={<Icon icon={CheckCircleIcon} size="lg" color="secondary" />}
          title={showDone ? 'No to-dos' : 'Nothing to do'} description="Ask in the chat to add one." />
      ) : (
        <List hasDividers edge="flush" header={<Text type="label" weight="semibold">{open} open</Text>}>
          {list.map(todo => (
            <ListItem
              key={todo.id}
              startContent={<Icon icon={CheckCircleIcon} size="sm" color={todo.done ? 'success' : 'secondary'} />}
              label={todo.done ? `${todo.title} (done)` : todo.title}
              description={<Text type="supporting">#{todo.id} · added {when(todo.created_at)}
                {todo.completed_at ? ` · done ${when(todo.completed_at)}` : ''}</Text>}
            />
          ))}
        </List>
      )}
    </Page>
  );
}
