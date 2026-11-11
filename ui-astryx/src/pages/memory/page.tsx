// The Memory view: the facts Personal Agent may recall in later chats, where they live, and a way to add or forget
// one. Forgetting asks first. The same Layout frame as the Tasks view.

import {useState} from 'react';

import {VStack, HStack, StackItem, Layout, LayoutContent} from '@astryxdesign/core/Layout';
import {Text, Heading} from '@astryxdesign/core/Text';
import {AlertDialog} from '@astryxdesign/core/AlertDialog';
import {Banner} from '@astryxdesign/core/Banner';
import {Button} from '@astryxdesign/core/Button';
import {Card} from '@astryxdesign/core/Card';
import {EmptyState} from '@astryxdesign/core/EmptyState';
import {Icon} from '@astryxdesign/core/Icon';
import {List, ListItem} from '@astryxdesign/core/List';
import {TextInput} from '@astryxdesign/core/TextInput';
import {Timestamp} from '@astryxdesign/core/Timestamp';
import {BookmarkIcon, LockClosedIcon, TrashIcon} from '@heroicons/react/24/outline';

import {useStore, type Memory} from '../../store';

export default function MemoryPage() {
  const {memories, forget, remember} = useStore();
  const [query, setQuery] = useState('');
  const [draft, setDraft] = useState('');
  const [toForget, setToForget] = useState<Memory | null>(null);
  const shown = memories.filter(m => m.text.toLowerCase().includes(query.trim().toLowerCase()));

  return (
    <Layout
      height="fill"
      contentWidth={840}
      content={
        <LayoutContent padding={6}>
          <VStack gap={5}>
            <VStack gap={1}>
              <Heading level={1}>Memory</Heading>
              <Text type="supporting">
                Facts I can recall in later chats. {memories.length} saved, in your workspace on this computer.
              </Text>
            </VStack>

            <Banner
              status="info"
              icon={<Icon icon={LockClosedIcon} size="md" />}
              title="Your memory stays here"
              description="It is given only to the local model. A Cloud or Backup message never includes it."
            />

            <Card padding={4}>
              <HStack gap={2} vAlign="end" wrap="wrap">
                <StackItem size="fill">
                  <TextInput label="Remember something new" value={draft} onChange={setDraft} placeholder="e.g. I'm vegetarian on weekdays" />
                </StackItem>
                <Button
                  label="Remember"
                  variant="primary"
                  isDisabled={!draft.trim()}
                  onClick={() => {
                    remember(draft);
                    setDraft('');
                  }}
                />
              </HStack>
            </Card>

            <TextInput label="Search memories" isLabelHidden value={query} onChange={setQuery} placeholder="Search your memories" />

            {shown.length === 0 ? (
              <EmptyState
                icon={<Icon icon={BookmarkIcon} size="lg" color="secondary" />}
                title={memories.length === 0 ? 'Nothing remembered yet' : 'No memory matches'}
                description={memories.length === 0 ? 'Say "remember that …" in a chat, or add one above.' : 'Try other words.'}
              />
            ) : (
              <List hasDividers edge="flush">
                {shown.map(m => (
                  <ListItem
                    key={m.id}
                    startContent={<Icon icon={BookmarkIcon} size="sm" color="secondary" />}
                    label={m.text}
                    description={
                      <Text type="supporting">
                        Memory #{m.id} · saved <Timestamp value={m.saved} format="relative" />
                      </Text>
                    }
                    endContent={
                      <Button
                        label={`Forget "${m.text}"`}
                        variant="ghost"
                        size="sm"
                        isIconOnly
                        icon={<Icon icon={TrashIcon} size="sm" />}
                        onClick={() => setToForget(m)}
                      />
                    }
                  />
                ))}
              </List>
            )}
          </VStack>
          <AlertDialog
            isOpen={toForget != null}
            onOpenChange={open => !open && setToForget(null)}
            title="Forget this memory?"
            description={`"${toForget?.text ?? ''}" will no longer be used in your chats. A backup copy stays in your memory backups.`}
            actionLabel="Forget"
            actionVariant="destructive"
            onAction={() => {
              if (toForget != null) forget(toForget.id);
              setToForget(null);
            }}
          />
        </LayoutContent>
      }
    />
  );
}
