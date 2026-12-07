// To-dos: the person's list (GET /api/todos), with the three things they can do to it here: add one, mark one done and
// delete one (asked first, as the chat asks). The chat does the same by words.

import {useState} from 'react';
import {AlertDialog} from '@astryxdesign/core/AlertDialog';
import {Button} from '@astryxdesign/core/Button';
import {CheckboxInput} from '@astryxdesign/core/CheckboxInput';
import {EmptyState} from '@astryxdesign/core/EmptyState';
import {Icon} from '@astryxdesign/core/Icon';
import {IconButton} from '@astryxdesign/core/IconButton';
import {HStack, StackItem} from '@astryxdesign/core/Layout';
import {List, ListItem} from '@astryxdesign/core/List';
import {Text} from '@astryxdesign/core/Text';
import {TextInput} from '@astryxdesign/core/TextInput';
import {CheckCircleIcon, CheckIcon, TrashIcon} from '@heroicons/react/24/outline';

import {api} from '../api/client';
import type {Todo} from '../api/types';
import {ErrorState, Loading, Page, useAction, useResource, when} from '../components/kit';

export default function TodosPage() {
  const [showDone, setShowDone] = useState(false);
  const [title, setTitle] = useState('');
  const [doomed, setDoomed] = useState<Todo | null>(null);
  const todos = useResource<{todos: Todo[]}>(
    signal => api.get(`/api/todos?include_done=${showDone ? 'true' : 'false'}`, signal), showDone);
  const action = useAction();
  const list = todos.data?.todos ?? [];
  const open = list.filter(t => !t.done).length;
  const busy = action.pending != null;

  const change = async (name: string, request: () => Promise<unknown>) => {
    const done = await action.run(name, async () => {
      await request();
      return true;
    });
    if (done) await todos.reload();
    return done === true;
  };

  const add = async () => {
    const wanted = title.trim();
    if (!wanted || busy) return;
    if (await change('add', () => api.post('/api/todos', {title: wanted}))) setTitle('');
  };

  const remove = async () => {
    if (!doomed) return;
    await change('delete', () => api.delete(`/api/todos/${doomed.id}`));
    setDoomed(null);
  };

  return (
    <Page
      title="To-dos"
      width={760}
      description="Add, tick off or delete here, or ask in the chat."
      actions={<CheckboxInput label="Show done" value={showDone} onChange={setShowDone} />}>
      <HStack gap={2} vAlign="end">
        <StackItem size="fill">
          <TextInput label="New to-do" value={title} placeholder="e.g. water the plants"
            onChange={value => {
              setTitle(value.slice(0, 200));
              action.clearError();
            }}
            onKeyDown={(e: React.KeyboardEvent) => {
              if (e.key === 'Enter') void add();
            }} />
        </StackItem>
        <Button label="Add" variant="primary" isLoading={action.pending === 'add'} isDisabled={!title.trim() || busy}
          onClick={() => void add()} />
      </HStack>
      <ErrorState error={action.error} />
      {todos.loading && !todos.data ? (
        <Loading label="Loading your to-dos" />
      ) : todos.error ? (
        <ErrorState error={todos.error} onRetry={() => void todos.reload()} />
      ) : list.length === 0 ? (
        <EmptyState icon={<Icon icon={CheckCircleIcon} size="lg" color="secondary" />}
          title={showDone ? 'No to-dos' : 'Nothing to do'} description="Add one above." />
      ) : (
        <List hasDividers edge="flush" header={<Text type="label" weight="semibold">{open} open</Text>}>
          {list.map(todo => (
            <ListItem
              key={todo.id}
              startContent={<Icon icon={CheckCircleIcon} size="sm" color={todo.done ? 'success' : 'secondary'} />}
              label={todo.done ? `${todo.title} (done)` : todo.title}
              description={<Text type="supporting">#{todo.id} · added {when(todo.created_at)}
                {todo.completed_at ? ` · done ${when(todo.completed_at)}` : ''}</Text>}
              endContent={
                <HStack gap={1}>
                  {!todo.done && (
                    <IconButton label={`Mark "${todo.title}" as done`} tooltip="Mark as done" variant="ghost"
                      icon={<Icon icon={CheckIcon} size="sm" />} isDisabled={busy}
                      isLoading={action.pending === `done-${todo.id}`}
                      onClick={() => void change(`done-${todo.id}`, () => api.post(`/api/todos/${todo.id}/complete`))} />
                  )}
                  <IconButton label={`Delete "${todo.title}"`} tooltip="Delete" variant="ghost"
                    icon={<Icon icon={TrashIcon} size="sm" />} isDisabled={busy} onClick={() => setDoomed(todo)} />
                </HStack>
              }
            />
          ))}
        </List>
      )}
      <AlertDialog
        isOpen={doomed != null}
        onOpenChange={isOpen => {
          if (!isOpen) setDoomed(null);
        }}
        title="Delete this to-do?"
        description={doomed ? `"${doomed.title}" is removed for good.` : ''}
        actionLabel="Delete"
        isActionLoading={action.pending === 'delete'}
        onAction={() => void remove()}
      />
    </Page>
  );
}
