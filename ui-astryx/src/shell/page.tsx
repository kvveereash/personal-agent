// Copyright (c) Meta Platforms, Inc. and affiliates.
// Scaffolded from the Astryx `shell-side-nav` page template; frame kept, content replaced with Personal Agent's
// navigation: new chat, search (the command palette), chat, tasks, memory, help, this tab's chats, and where the
// model runs.

'use client';

import {useEffect, useMemo, type ReactNode} from 'react';
import {AppShell} from '@astryxdesign/core/AppShell';
import {Divider} from '@astryxdesign/core/Divider';
import {SideNav, SideNavHeading, SideNavItem, SideNavSection} from '@astryxdesign/core/SideNav';
import {NavIcon} from '@astryxdesign/core/NavIcon';
import {Icon} from '@astryxdesign/core/Icon';
import {Kbd} from '@astryxdesign/core/Kbd';
import {MoreMenu} from '@astryxdesign/core/MoreMenu';
import {StatusDot} from '@astryxdesign/core/StatusDot';
import {CommandPalette} from '@astryxdesign/core/CommandPalette';
import {createStaticSource} from '@astryxdesign/core/Typeahead';
import {VStack} from '@astryxdesign/core/Stack';
import {
  ShieldCheckIcon,
  PencilSquareIcon,
  MagnifyingGlassIcon,
  ChatBubbleLeftRightIcon,
  ClipboardDocumentCheckIcon,
  CircleStackIcon,
  QuestionMarkCircleIcon,
  Cog6ToothIcon,
  ComputerDesktopIcon,
  ClockIcon,
} from '@heroicons/react/24/outline';

import {CHATS, MODEL} from '../data';
import {useStore} from '../store';

function ChatItem({label, isSelected, onSelect}: {label: string; isSelected?: boolean; onSelect: () => void}) {
  return (
    <SideNavItem
      label={label}
      isSelected={isSelected}
      onClick={onSelect}
      actions={
        <MoreMenu
          size="sm"
          label={`Options for ${label}`}
          items={[
            {label: 'Rename', onClick: () => {}},
            {label: 'Delete', onClick: () => {}},
          ]}
        />
      }
    />
  );
}

export default function Shell({children}: {children: ReactNode}) {
  const {view, setView, tasks, messages, newChat, send, paletteOpen, setPaletteOpen, openTask} = useStore();
  const isFirstChat = messages[0]?.id === 'm1'; // the seeded chat; a new chat is not in this list yet
  const needYou = tasks.filter(t => ['awaiting_confirmation', 'waiting'].includes(t.status)).length;
  const running = tasks.some(t => t.status === 'running');

  // Ctrl+K / Cmd+K opens the command palette from anywhere
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        setPaletteOpen(true);
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [setPaletteOpen]);

  const source = useMemo(
    () =>
      createStaticSource([
        {id: 'new', label: 'New chat'},
        {id: 'chat', label: 'Go to chat'},
        {id: 'tasks', label: 'Go to tasks'},
        {id: 'memory', label: 'Go to memory'},
        {id: 'help', label: 'Help: what can you do?'},
        ...tasks.map(t => ({id: `task:${t.id}`, label: `Task: ${t.objective}`})),
        ...[...CHATS.today, ...CHATS.earlier].map(c => ({id: `chatlog:${c}`, label: `Chat: ${c}`})),
      ]),
    [tasks],
  );

  const run = (value: string) => {
    setPaletteOpen(false);
    if (value === 'new') newChat();
    else if (value === 'chat' || value.startsWith('chatlog:')) setView('chat');
    else if (value === 'tasks' || value === 'memory') setView(value);
    else if (value === 'help') send('help');
    else if (value.startsWith('task:')) {
      openTask(value.slice(5));
      setView('tasks');
    }
  };

  return (
    <AppShell
      contentPadding={0}
      sideNav={
        <SideNav
          collapsible
          resizable={{defaultWidth: 280, minWidth: 220, maxWidth: 380}}
          header={
            <SideNavHeading
              heading="Personal Agent"
              icon={<NavIcon icon={<Icon icon={ShieldCheckIcon} size="sm" />} />}
              headingHref="#"
            />
          }
          footer={
            <SideNavSection title="This computer" isHeaderHidden>
              <SideNavItem
                label={`Local · ${MODEL.name}`}
                icon={ComputerDesktopIcon}
                endContent={<StatusDot variant="success" label="Ollama is running" />}
              />
              <SideNavItem label="Settings" icon={Cog6ToothIcon} href="#" />
            </SideNavSection>
          }>
          <SideNavSection title="Menu" isHeaderHidden>
            <SideNavItem label="New chat" icon={PencilSquareIcon} isSelected={view === 'home'} onClick={newChat} />
            <SideNavItem
              label="Search"
              icon={MagnifyingGlassIcon}
              onClick={() => setPaletteOpen(true)}
              endContent={<Kbd keys="mod+K" />}
            />
            <SideNavItem label="Chat" icon={ChatBubbleLeftRightIcon} isSelected={view === 'chat'} onClick={() => setView('chat')} />
            <SideNavItem
              label="Tasks"
              icon={ClipboardDocumentCheckIcon}
              isSelected={view === 'tasks'}
              onClick={() => setView('tasks')}
              endContent={
                running ? (
                  <StatusDot variant="accent" label="A task is running" isPulsing />
                ) : needYou > 0 ? (
                  <StatusDot variant="warning" label={`${needYou} tasks need you`} />
                ) : undefined
              }
            />
            <SideNavItem label="Memory" icon={CircleStackIcon} isSelected={view === 'memory'} onClick={() => setView('memory')} />
            <SideNavItem label="Help" icon={QuestionMarkCircleIcon} onClick={() => send('help')} />
          </SideNavSection>
          <Divider />
          <SideNavSection title="Chats" isHeaderHidden>
            <SideNavItem label="Today" icon={ClockIcon} collapsible={{defaultIsCollapsed: false}}>
              <VStack gap={0.5}>
                {CHATS.today.map((label, i) => (
                  <ChatItem key={label} label={label} isSelected={view === 'chat' && isFirstChat && i === 0} onSelect={() => setView('chat')} />
                ))}
              </VStack>
            </SideNavItem>
            <SideNavItem label="Earlier" icon={ClockIcon} collapsible={{defaultIsCollapsed: true}}>
              <VStack gap={0.5}>
                {CHATS.earlier.map(label => (
                  <ChatItem key={label} label={label} onSelect={() => setView('chat')} />
                ))}
              </VStack>
            </SideNavItem>
          </SideNavSection>
        </SideNav>
      }>
      {children}
      <CommandPalette
        isOpen={paletteOpen}
        onOpenChange={setPaletteOpen}
        searchSource={source}
        onValueChange={run}
        label="Search chats, tasks and commands"
        emptyBootstrapText="Type to search chats, tasks and commands"
      />
    </AppShell>
  );
}
