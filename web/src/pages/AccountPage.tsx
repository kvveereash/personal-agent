// Scaffolded from the Astryx `settings` page template: its stacked sections (a title and explanation beside each
// section's content, on a Grid that folds to one column on a phone) kept; content is the W6 account API. Settings
// have no API yet, so that section is shown as pending rather than faked.

import {useState} from 'react';
import {VStack, HStack} from '@astryxdesign/core/Layout';
import {Text, Heading} from '@astryxdesign/core/Text';
import {AlertDialog} from '@astryxdesign/core/AlertDialog';
import {Banner} from '@astryxdesign/core/Banner';
import {Button} from '@astryxdesign/core/Button';
import {Dialog, DialogHeader} from '@astryxdesign/core/Dialog';
import {Divider} from '@astryxdesign/core/Divider';
import {Grid} from '@astryxdesign/core/Grid';
import {Link} from '@astryxdesign/core/Link';
import {TextInput} from '@astryxdesign/core/TextInput';

import {api} from '../api/client';
import type {Account, Sessions} from '../api/types';
import {useAuth} from '../auth';
import {useChat} from '../chat/ChatProvider';
import {ErrorState, Loading, Page, useAction, useResource, when} from '../components/kit';

export const CONFIRM_WORD = 'DELETE'; // the word the API (and the hosted page) asks for

function Section({title, description, children}: {title: string; description: string; children: React.ReactNode}) {
  return (
    <Grid columns={{minWidth: 300}} gap={10}>
      <VStack gap={1}>
        <Heading level={3}>{title}</Heading>
        <Text type="supporting" color="secondary">{description}</Text>
      </VStack>
      <VStack gap={3}>{children}</VStack>
    </Grid>
  );
}

function count(value: number | null, one: string, many: string): string {
  if (value == null) return `? ${many}`;
  return `${value} ${value === 1 ? one : many}`;
}

export default function AccountPage() {
  const {signOut, forget} = useAuth();
  const {forgetChats} = useChat();
  const account = useResource<Account>(signal => api.get('/api/account', signal));
  const sessions = useResource<Sessions>(signal => api.get('/api/account/sessions', signal));
  const action = useAction();
  const [clearOpen, setClearOpen] = useState(false);
  const [deleteOpen, setDeleteOpen] = useState(false);
  const [typed, setTyped] = useState('');
  const [cleared, setCleared] = useState<number | null>(null);

  if (account.loading && !account.data) return <Page title="Account"><Loading label="Loading your account" /></Page>;
  if (account.error && !account.data) {
    return <Page title="Account"><ErrorState error={account.error} onRetry={() => void account.reload()} /></Page>;
  }
  const a = account.data!;
  const s = a.storage;

  const clearHistory = () =>
    action.run('clear', async () => {
      const body = await api.delete<{deleted_messages: number}>('/api/account/chats', {confirm: CONFIRM_WORD});
      setCleared(body.deleted_messages);
      setClearOpen(false);
      forgetChats();
      void account.reload();
    });

  const deleteAccount = () =>
    action.run('delete', async () => {
      await api.delete('/api/account', {confirm: typed});
      setDeleteOpen(false);
      forget({kind: 'deleted'}); // the backend already ended this session and cleared its cookie
    });

  return (
    <Page title="Account" width={1080}>
      <ErrorState error={action.error} />
      <Section title="You" description="Who is signed in, and for how long.">
        <Text weight="semibold">{a.display_name}</Text>
        {a.email && a.email !== a.display_name && <Text type="supporting">{a.email}</Text>}
        <Text type="supporting" color="secondary">
          Signed in {when(a.signed_in_at)}; this sign-in lasts until {when(a.expires_at)}.
        </Text>
        {sessions.data && !a.guest && (
          <Text type="supporting" color="secondary">
            Signed in with {sessions.data.current.provider}. {sessions.data.note}
          </Text>
        )}
        <HStack>
          <Button label="Sign out" variant="secondary" onClick={() => void signOut()} />
        </HStack>
      </Section>

      <Divider />

      <Section title="Model and privacy" description="What answers you, and where your data is kept.">
        <Text>{a.model} on {a.provider}</Text>
        <Text type="supporting">{a.where}</Text>
        <Text type="supporting" color="secondary">
          This is the only model offered, so there is nothing to choose: no other model or provider is ever used
          instead, even when a limit is reached.
        </Text>
        <Text type="supporting" color="secondary">{a.data_location}</Text>
      </Section>

      <Divider />

      {a.guest ? (
        <Section title="Temporary demo account" description="Made-up data, removed when the demo ends.">
          <Text type="supporting">
            Everything under this account is removed after {when(a.expires_at)}. Downloading or deleting an account is
            for signed-in people only.
          </Text>
        </Section>
      ) : (
      <>
      <Section title="Your data" description="What is kept under your account, and a copy to download.">
        <Text type="supporting">
          {count(s.memory_facts, 'saved fact', 'saved facts')} · {count(s.history_messages, 'chat message',
            'chat messages')} · {count(s.todos_open, 'open to-do', 'open to-dos')} · {count(s.notes, 'note', 'notes')}
          {' · '}{count(s.tasks, 'task', 'tasks')}
        </Text>
        <HStack>
          <Link href="/api/account/export" download="personal-agent-my-data.zip" isStandalone>
            Download my data (zip)
          </Link>
        </HStack>
        <Text type="supporting" color="secondary">
          Your to-dos, notes, saved facts, chat history, settings and today's usage, as readable files.
        </Text>
      </Section>

      <Divider />

      <Section title="Chat history" description="Delete every saved chat. Saved facts, notes, to-dos and tasks stay.">
        {cleared != null && <Banner status="success" title={`Deleted ${cleared} chat message${cleared === 1 ? '' : 's'}.`} />}
        <HStack>
          <Button label="Delete my chat history" variant="secondary" onClick={() => setClearOpen(true)} />
        </HStack>
      </Section>

      <Divider />

      <Section title="Settings" description="Your display name and other preferences.">
        <Banner status="info" title="Not available yet"
          description="Changing settings from the app is planned for a later update. Nothing here can be changed now." />
      </Section>

      <Divider />

      <Section title="Delete my account" description="Everything kept under your account, for good.">
        <Text type="supporting">
          This deletes your chat history, saved facts, notes, to-dos, tasks, settings and usage records, then signs
          you out. It can't be undone. Download your data first if you want a copy.
        </Text>
        <HStack>
          <Button label="Delete my account" variant="destructive" onClick={() => {
            setTyped('');
            setDeleteOpen(true);
          }} />
        </HStack>
      </Section>
      </>
      )}

      <AlertDialog
        isOpen={clearOpen}
        onOpenChange={setClearOpen}
        title="Delete your whole chat history?"
        description="Every saved chat is deleted. Saved facts, notes, to-dos and tasks stay."
        actionLabel="Delete my history"
        isActionLoading={action.pending === 'clear'}
        onAction={() => void clearHistory()}
      />

      <Dialog isOpen={deleteOpen} onOpenChange={setDeleteOpen} purpose="form" width={460}>
        <DialogHeader title="Delete your account?" onOpenChange={setDeleteOpen} hasDivider />
        <VStack gap={3} padding={5}>
          <Text>
            Everything kept under your account is deleted for good, and you are signed out. Type {CONFIRM_WORD} to
            confirm.
          </Text>
          <TextInput label={`Type ${CONFIRM_WORD} to confirm`} value={typed} onChange={setTyped} />
          <HStack gap={2} hAlign="end">
            <Button label="Keep my account" variant="ghost" onClick={() => setDeleteOpen(false)} />
            <Button label="Delete my account" variant="destructive" isLoading={action.pending === 'delete'}
              isDisabled={typed !== CONFIRM_WORD} onClick={() => void deleteAccount()} />
          </HStack>
        </VStack>
      </Dialog>
    </Page>
  );
}
