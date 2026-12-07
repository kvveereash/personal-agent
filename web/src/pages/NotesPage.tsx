// Notes: the person's notes (GET /api/notes) and one open for reading (GET /api/notes/{name}). Notes are written by the
// chat ("save a note called …") and by research tasks; this page reads them.

import {VStack, HStack, StackItem} from '@astryxdesign/core/Layout';
import {Text, Heading} from '@astryxdesign/core/Text';
import {Card} from '@astryxdesign/core/Card';
import {EmptyState} from '@astryxdesign/core/EmptyState';
import {Grid} from '@astryxdesign/core/Grid';
import {Icon} from '@astryxdesign/core/Icon';
import {List, ListItem} from '@astryxdesign/core/List';
import {Markdown} from '@astryxdesign/core/Markdown';
import {DocumentTextIcon} from '@heroicons/react/24/outline';

import {api, seg} from '../api/client';
import {ErrorState, Loading, Page, useResource} from '../components/kit';
import {useRouter} from '../router';

function Reader({name}: {name: string}) {
  const note = useResource<{name: string; content: string}>(signal => api.get(`/api/notes/${seg(name)}`, signal), name);
  if (note.loading && !note.data) return <Loading label="Opening the note" />;
  if (note.error) return <ErrorState error={note.error} title={note.error.status === 404 ? 'No note with that name'
    : undefined} onRetry={() => void note.reload()} />;
  return (
    <VStack gap={3}>
      <Heading level={2}>{note.data?.name}</Heading>
      <Markdown headingLevelStart={3}>{note.data?.content ?? ''}</Markdown>
    </VStack>
  );
}

export default function NotesPage({name}: {name: string | null}) {
  const {navigate} = useRouter();
  const notes = useResource<{notes: string[]}>(signal => api.get('/api/notes', signal));
  const list = notes.data?.notes ?? [];

  return (
    <Page title="Notes" description={'Your notes. To write one, ask in the chat, for example "make a note that the '
      + 'tickets are in the blue folder".'}>
      {notes.loading && !notes.data ? (
        <Loading label="Loading your notes" />
      ) : notes.error ? (
        <ErrorState error={notes.error} onRetry={() => void notes.reload()} />
      ) : list.length === 0 ? (
        <EmptyState icon={<Icon icon={DocumentTextIcon} size="lg" color="secondary" />} title="No notes yet"
          description="Notes you save in the chat, or that a research task saves, appear here." />
      ) : (
        <Grid columns={{minWidth: 260}} gap={4}>
          <List hasDividers edge="flush" header={<Text type="label" weight="semibold">{list.length} notes</Text>}>
            {list.map(note => (
              <ListItem key={note} label={note} isSelected={note === name}
                startContent={<Icon icon={DocumentTextIcon} size="sm" color="secondary" />}
                onClick={() => navigate({page: 'notes', name: note})} />
            ))}
          </List>
          <Card padding={5}>
            {name ? <Reader name={name} /> : (
              <HStack><StackItem size="fill"><Text type="supporting" color="secondary">Pick a note to read it.</Text>
              </StackItem></HStack>
            )}
          </Card>
        </Grid>
      )}
    </Page>
  );
}
