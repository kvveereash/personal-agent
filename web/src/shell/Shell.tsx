// Scaffolded from the Astryx `shell-side-nav` page template (by way of the ui-astryx prototype): frame kept, content
// replaced with the hosted app's navigation, the person's saved chats (GET /api/chat/history) and their account.
// On a phone the AppShell turns the side navigation into a drawer behind a menu button.

import {type ReactNode} from 'react';
import {AppShell} from '@astryxdesign/core/AppShell';
import {Banner} from '@astryxdesign/core/Banner';
import {Divider} from '@astryxdesign/core/Divider';
import {SideNav, SideNavHeading, SideNavItem, SideNavSection} from '@astryxdesign/core/SideNav';
import {NavIcon} from '@astryxdesign/core/NavIcon';
import {Icon} from '@astryxdesign/core/Icon';
import {StatusDot} from '@astryxdesign/core/StatusDot';
import {VStack} from '@astryxdesign/core/Stack';
import {
  ArrowRightStartOnRectangleIcon,
  ChartBarIcon,
  ChatBubbleLeftRightIcon,
  CheckCircleIcon,
  CircleStackIcon,
  ClipboardDocumentCheckIcon,
  ClockIcon,
  CloudIcon,
  ComputerDesktopIcon,
  DocumentTextIcon,
  PencilSquareIcon,
  ShieldCheckIcon,
  UserCircleIcon,
} from '@heroicons/react/24/outline';

import {useAuth, useMe} from '../auth';
import {chatTitle, useChat} from '../chat/ChatProvider';
import {when} from '../components/kit';
import {useRouter, type Route} from '../router';

const PAGES: {page: Route['page']; label: string; icon: typeof ChatBubbleLeftRightIcon; route: Route}[] = [
  {page: 'chat', label: 'Chat', icon: ChatBubbleLeftRightIcon, route: {page: 'chat'}},
  {page: 'tasks', label: 'Tasks', icon: ClipboardDocumentCheckIcon, route: {page: 'tasks', taskId: null}},
  {page: 'memory', label: 'Memory', icon: CircleStackIcon, route: {page: 'memory'}},
  {page: 'notes', label: 'Notes', icon: DocumentTextIcon, route: {page: 'notes', name: null}},
  {page: 'todos', label: 'To-dos', icon: CheckCircleIcon, route: {page: 'todos'}},
  {page: 'usage', label: 'Usage', icon: ChartBarIcon, route: {page: 'usage'}},
];

export default function Shell({children}: {children: ReactNode}) {
  const {route, navigate} = useRouter();
  const {signOut} = useAuth();
  const me = useMe();
  const {history, busy, newChat} = useChat();
  // newest first in the sidebar; the API lists them oldest first, so keep each one's own index for its route
  const chats = history.map((chat, index) => ({index, title: chatTitle(chat)})).reverse();

  return (
    <AppShell
      contentPadding={0}
      banner={
        me.guest ? (
          <Banner status="info" container="section" title="Temporary demo account"
            description={`Made-up data, removed after ${when(me.expires_at)}. Don't enter personal information.`} />
        ) : undefined
      }
      sideNav={
        <SideNav
          collapsible
          resizable={{defaultWidth: 272, minWidth: 220, maxWidth: 380, autoSaveId: 'pa-side-nav'}}
          header={
            <SideNavHeading
              heading="Personal Agent"
              icon={<NavIcon icon={<Icon icon={ShieldCheckIcon} size="sm" />} />}
            />
          }
          footer={
            <SideNavSection title="You" isHeaderHidden>
              <SideNavItem
                label={me.display_name}
                icon={UserCircleIcon}
                isSelected={route.page === 'account'}
                onClick={() => navigate({page: 'account'})}
              />
              <SideNavItem label="Sign out" icon={ArrowRightStartOnRectangleIcon} onClick={() => void signOut()} />
              <SideNavItem
                label={me.local_model ? 'Ollama · Local' : 'Groq · Cloud'}
                icon={me.local_model ? ComputerDesktopIcon : CloudIcon}
                endContent={<StatusDot variant={busy ? 'accent' : 'success'} label={busy ? 'Answering' : 'Ready'}
                  isPulsing={busy} />}
              />
            </SideNavSection>
          }>
          <SideNavSection title="Menu" isHeaderHidden>
            <SideNavItem
              label="New chat"
              icon={PencilSquareIcon}
              isDisabled={busy}
              onClick={() => {
                void newChat();
                navigate({page: 'chat'});
              }}
            />
            {PAGES.map(item => (
              <SideNavItem
                key={item.page}
                label={item.label}
                icon={item.icon}
                isSelected={route.page === item.page}
                onClick={() => navigate(item.route)}
              />
            ))}
          </SideNavSection>
          <Divider />
          <SideNavSection title="Earlier chats" isHeaderHidden>
            <SideNavItem label="Earlier chats" icon={ClockIcon} collapsible={{defaultIsCollapsed: false}}>
              <VStack gap={0.5}>
                {chats.length === 0 ? (
                  <SideNavItem label="No saved chats yet" isDisabled />
                ) : (
                  chats.map(chat => (
                    <SideNavItem
                      key={chat.index}
                      label={chat.title}
                      isSelected={route.page === 'history' && route.index === chat.index}
                      onClick={() => navigate({page: 'history', index: chat.index})}
                    />
                  ))
                )}
              </VStack>
            </SideNavItem>
          </SideNavSection>
        </SideNav>
      }>
      {children}
    </AppShell>
  );
}
