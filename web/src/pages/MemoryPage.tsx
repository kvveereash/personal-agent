// The Memory view (from the ui-astryx prototype): the facts the assistant may recall, with search (GET /api/memory?q=).
// Forgetting a fact from here has no API yet (it was not part of W6), so the control is shown disabled with the reason,
// never faked. Facts are added by saying "remember that …" in the chat.

import {useState} from 'react';
import {Text} from '@astryxdesign/core/Text';
import {Banner} from '@astryxdesign/core/Banner';
import {Button} from '@astryxdesign/core/Button';
import {EmptyState} from '@astryxdesign/core/EmptyState';
import {Icon} from '@astryxdesign/core/Icon';
import {List, ListItem} from '@astryxdesign/core/List';
import {TextInput} from '@astryxdesign/core/TextInput';
import {BookmarkIcon, LockClosedIcon, TrashIcon} from '@heroicons/react/24/outline';

import {api} from '../api/client';
import type {Fact} from '../api/types';
import {ErrorState, Loading, Page, useResource, when} from '../components/kit';

export const FORGET_PENDING = "Deleting a memory from this page isn't available yet. It's planned for a later update.";

export default function MemoryPage() {
  const [query, setQuery] = useState('');
  const [search, setSearch] = useState('');
  const memory = useResource<{facts: Fact[]; total: number}>(
    signal => api.get(`/api/memory${search ? `?q=${encodeURIComponent(search)}` : ''}`, signal), search);
  const facts = memory.data?.facts ?? [];

  return (
    <Page
      title="Memory"
      width={840}
      description={memory.data ? `Facts I can recall in later chats. ${memory.data.total} saved, under your account.`
        : 'Facts I can recall in later chats.'}>
      <Banner status="info" icon={<Icon icon={LockClosedIcon} size="md" />} title="Only you can see these"
        description={'To add one, say "remember that …" in the chat. They are kept in the app\'s database under '
          + 'your account.'} />
      <TextInput
        label="Search your memory"
        value={query}
        onChange={setQuery}
        placeholder="Search your saved facts, then press Enter"
        onKeyDown={(e: React.KeyboardEvent) => {
          if (e.key === 'Enter') setSearch(query.trim());
        }}
      />
      {memory.loading && !memory.data ? (
        <Loading label="Loading your memory" />
      ) : memory.error ? (
        <ErrorState error={memory.error} onRetry={() => void memory.reload()} />
      ) : facts.length === 0 ? (
        <EmptyState icon={<Icon icon={BookmarkIcon} size="lg" color="secondary" />}
          title={search ? 'No saved fact matches' : 'Nothing saved yet'}
          description={search ? 'Try other words.' : 'Say "remember that …" in the chat to save a fact.'} />
      ) : (
        <List hasDividers edge="flush">
          {facts.map(fact => (
            <ListItem
              key={fact.id}
              startContent={<Icon icon={BookmarkIcon} size="sm" color="secondary" />}
              label={fact.content}
              description={<Text type="supporting">#{fact.id} · {fact.category} · saved {when(fact.created_at)}</Text>}
              endContent={
                <Button label={`Forget #${fact.id} (not available yet)`} tooltip={FORGET_PENDING} variant="ghost"
                  size="sm" isIconOnly isDisabled icon={<Icon icon={TrashIcon} size="sm" />} />
              }
            />
          ))}
        </List>
      )}
    </Page>
  );
}
