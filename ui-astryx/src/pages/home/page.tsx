// Copyright (c) Meta Platforms, Inc. and affiliates.
// Scaffolded from the Astryx `ai-chat-landing` page template; frame, gap and padding kept. Content replaced with
// Personal Agent's start screen: what it really does, grouped, each card filling in the start of a request.

'use client';

import {useRef, useState, type CSSProperties} from 'react';

import {Layout, LayoutContent, VStack, HStack} from '@astryxdesign/core/Layout';
import {Text, Heading} from '@astryxdesign/core/Text';
import {
  ChatComposer,
  ChatComposerInput,
  type ChatComposerInputHandle,
  type ChatComposerTrigger,
} from '@astryxdesign/core/Chat';
import {createStaticSource, TypeaheadItem, type SearchableItem} from '@astryxdesign/core/Typeahead';
import {ToggleButton, ToggleButtonGroup} from '@astryxdesign/core/ToggleButton';
import {ClickableCard} from '@astryxdesign/core/ClickableCard';
import {Grid} from '@astryxdesign/core/Grid';
import {Icon} from '@astryxdesign/core/Icon';
import {Kbd} from '@astryxdesign/core/Kbd';
import {
  ShieldCheckIcon,
  CheckCircleIcon,
  GlobeAltIcon,
  BookmarkIcon,
  CalendarDaysIcon,
  DocumentTextIcon,
  MagnifyingGlassIcon,
  ListBulletIcon,
  ArchiveBoxIcon,
} from '@heroicons/react/24/outline';

import {MODEL} from '../../data';
import {useStore} from '../../store';
import {ModeMenu} from '../../ModeMenu';

// Fill the content area so the greeting and composer stay vertically centered.
const pageStyle: CSSProperties = {minHeight: '100%'};
const composerInput: CSSProperties = {minHeight: 84};
const categories: CSSProperties = {paddingInline: 'var(--spacing-3)'};

type Suggestion = {heading: string; body: string; prompt: string; icon: typeof CheckCircleIcon};

// Each card is something the agent really does; it puts the start of the request in the box to finish and send.
const CATEGORY_SUGGESTIONS: Record<string, Suggestion[]> = {
  organise: [
    {heading: 'Plan my day', body: 'A plan, then your to-dos added once you approve', icon: CalendarDaysIcon,
      prompt: 'plan my day: '},
    {heading: 'Add a to-do', body: 'Kept in your list on this computer', icon: CheckCircleIcon,
      prompt: 'Add to my to-dos: '},
    {heading: 'Show my to-dos', body: 'Your open list, read by code', icon: ListBulletIcon,
      prompt: 'show my to-dos'},
  ],
  find: [
    {heading: 'Research a topic', body: 'Reads one page and checks the sources', icon: GlobeAltIcon,
      prompt: 'research '},
    {heading: 'Research and save', body: 'The summary saved as a note, after you approve', icon: DocumentTextIcon,
      prompt: 'research  and save the findings in my notes'},
    {heading: 'Search my notes', body: 'Only your notes, never the web', icon: MagnifyingGlassIcon,
      prompt: 'search my notes for '},
  ],
  keep: [
    {heading: 'Remember something', body: 'A fact it can recall in later chats', icon: BookmarkIcon,
      prompt: 'Remember that '},
    {heading: 'Save a note', body: 'A Markdown note in your workspace', icon: DocumentTextIcon,
      prompt: 'Save a note called ideas: '},
    {heading: 'Memory backups', body: 'See and restore your saved facts', icon: ArchiveBoxIcon,
      prompt: 'memory backups'},
  ],
};

const CATEGORIES = [
  {key: 'organise', label: 'Organise', icon: CalendarDaysIcon},
  {key: 'find', label: 'Find out', icon: GlobeAltIcon},
  {key: 'keep', label: 'Keep', icon: BookmarkIcon},
] as const;

// Composer trigger: the commands code answers, with no model call.
const COMMAND_ITEMS: SearchableItem<{description: string}>[] = [
  {id: 'help', label: 'help', auxiliaryData: {description: 'What I can do, and the commands'}},
  {id: 'todos', label: 'todos', auxiliaryData: {description: 'Show your to-do list'}},
  {id: 'notes', label: 'notes', auxiliaryData: {description: 'List your notes'}},
  {id: 'memory', label: 'memory status', auxiliaryData: {description: 'What is saved, and where'}},
];

const commandTrigger: ChatComposerTrigger = {
  character: '/',
  searchSource: createStaticSource(COMMAND_ITEMS),
  renderItem: item => (
    <TypeaheadItem item={item} description={(item.auxiliaryData as {description: string})?.description} />
  ),
  onSelect: item => ({value: `/${item.label}`, label: `/${item.label}`, variant: 'yellow'}),
};

function greeting(): string {
  const h = new Date().getHours();
  return h < 12 ? 'Good morning' : h < 18 ? 'Good afternoon' : 'Good evening';
}

export default function HomePage() {
  const {send, mode} = useStore();
  const [category, setCategory] = useState<string | null>('organise');
  const composerInputRef = useRef<ChatComposerInputHandle>(null);
  const suggestions = category ? CATEGORY_SUGGESTIONS[category] : null;

  const applySuggestion = (prompt: string) => {
    const input = composerInputRef.current;
    if (!input) {
      return;
    }
    input.focus();
    if (document.activeElement) {
      window.getSelection()?.selectAllChildren(document.activeElement);
    }
    input.insertText(prompt);
  };

  return (
    <Layout
      height="fill"
      contentWidth={720}
      padding={6}
      content={
        <LayoutContent>
          <VStack gap={8} vAlign="center" style={pageStyle}>
            {/* Greeting */}
            <VStack gap={1}>
              <HStack gap={2} vAlign="center">
                <Icon icon={ShieldCheckIcon} size="md" color="accent" />
                <Text type="large" as="h2">
                  {greeting()}
                </Text>
              </HStack>
              <Text type="display-2" as="h1">
                What should we do?
              </Text>
              <Text type="supporting">
                Everything stays on this computer with {MODEL.name}, unless you choose the cloud for one message.
              </Text>
            </VStack>

            {/* Composer */}
            <ChatComposer
              onSubmit={value => send(value)}
              placeholder={mode === 'local' ? 'Ask, plan, research or remember…' : 'One message for the cloud model'}
              input={
                <ChatComposerInput handleRef={composerInputRef} triggers={[commandTrigger]} style={composerInput} />
              }
              headerContext={
                <HStack gap={1} vAlign="center">
                  <Text type="supporting">Commands</Text>
                  <Kbd keys="/" />
                  <Text type="supporting">· search</Text>
                  <Kbd keys="mod+K" />
                </HStack>
              }
              footerActions={<ModeMenu />}
            />

            {/* Category filters + suggestion cards */}
            <VStack gap={6} style={categories}>
              <ToggleButtonGroup label="What to do" value={category} onChange={setCategory} size="lg">
                {CATEGORIES.map(cat => (
                  <ToggleButton key={cat.key} value={cat.key} label={cat.label} icon={<Icon icon={cat.icon} size="sm" />} />
                ))}
              </ToggleButtonGroup>
              {suggestions && (
                <Grid columns={{minWidth: 200}} gap={3}>
                  {suggestions.map(suggestion => (
                    <ClickableCard
                      key={suggestion.heading}
                      label={suggestion.heading}
                      variant="muted"
                      padding={3}
                      onClick={() => applySuggestion(suggestion.prompt)}>
                      <VStack gap={1}>
                        <Icon icon={suggestion.icon} size="md" color="secondary" />
                        <Heading level={4}>{suggestion.heading}</Heading>
                        <Text type="body" color="secondary" size="xsm">
                          {suggestion.body}
                        </Text>
                      </VStack>
                    </ClickableCard>
                  ))}
                </Grid>
              )}
            </VStack>
          </VStack>
        </LayoutContent>
      }
    />
  );
}
