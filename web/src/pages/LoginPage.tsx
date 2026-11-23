// Scaffolded from the Astryx `login-sso` page template: its centred card frame and spacing kept; the email and password
// steps replaced by the one way in this app has, the backend's Google sign-in (/auth/login, W3). No credential is
// typed here and nothing about the account is stored in the browser.

import {Center} from '@astryxdesign/core/Center';
import {VStack} from '@astryxdesign/core/Layout';
import {Text} from '@astryxdesign/core/Text';
import {Button} from '@astryxdesign/core/Button';
import {Card} from '@astryxdesign/core/Card';
import {Banner} from '@astryxdesign/core/Banner';
import {Divider} from '@astryxdesign/core/Divider';
import {Icon} from '@astryxdesign/core/Icon';
import {NavIcon} from '@astryxdesign/core/NavIcon';
import {ShieldCheckIcon} from '@heroicons/react/24/outline';

import {useAuth, type SignedOutReason} from '../auth';

// /auth/callback's short codes (api/oidc.py, auth.identify): each with a sentence for the person
const REFUSED: Record<string, string> = {
  not_allowed: "This Google account isn't on the list of people who can use this app.",
  email_not_verified: 'Please verify your email address with Google first, then sign in again.',
  issuer_not_allowed: 'This sign-in provider is not accepted here.',
  expired: 'That sign-in took too long. Please try again.',
  issued_in_future: 'That sign-in looked invalid. Please try again.',
  missing_claims: 'Google did not send your account details. Please try again.',
  no_issue_time: 'That sign-in could not be checked. Please try again.',
};

export function reasonText(reason: SignedOutReason | null): {status: 'info' | 'warning' | 'error'; text: string} | null {
  if (!reason) return null;
  switch (reason.kind) {
    case 'ended':
      return {status: 'info', text: 'Your session has ended. Please sign in again.'};
    case 'signed_out':
      return {status: 'info', text: 'You are signed out.'};
    case 'deleted':
      return {status: 'info', text: 'Your account and everything kept under it have been deleted.'};
    case 'not_allowed':
      return {status: 'warning', text: reason.message};
    case 'signin_failed':
      return {status: 'error', text: "Sign-in didn't complete. Please try again."};
    case 'signin_refused':
      return {status: 'warning', text: REFUSED[reason.code] ?? "Sign-in wasn't accepted. Please try again."};
    case 'unavailable':
      return {status: 'error', text: reason.message};
  }
}

export default function LoginPage({reason}: {reason: SignedOutReason | null}) {
  const {signIn} = useAuth();
  const message = reasonText(reason);
  return (
    <Center axis="both" padding={6} height="100%">
      <Card padding={8} width="100%" maxWidth={420}>
        <VStack gap={4} hAlign="stretch">
          <VStack gap={2} hAlign="center">
            <NavIcon icon={<Icon icon={ShieldCheckIcon} size="md" />} />
            <Text type="display-2" as="h1">
              Personal Agent
            </Text>
            <Text type="body" color="secondary" size="sm">
              Your own assistant: chats, memories, notes, to-dos and tasks, kept under your account and no one
              else's.
            </Text>
          </VStack>

          {message && <Banner status={message.status} title={message.text} />}

          <Button label="Continue with Google" variant="primary" size="lg" onClick={signIn} />

          <Divider />

          <Text type="supporting" color="secondary">
            You sign in with Google on Google's own page. This app never sees your password; it keeps only your name,
            email and a private account id, in a secure cookie your browser can't read.
          </Text>
        </VStack>
      </Card>
    </Center>
  );
}
