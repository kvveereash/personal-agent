// Usage: the person's own numbers today against their limits (GET /api/usage), and this chat's message count
// (GET /api/chat). Never the shared totals. Limits start again at midnight UTC.

import {VStack} from '@astryxdesign/core/Layout';
import {Text, Heading} from '@astryxdesign/core/Text';
import {Banner} from '@astryxdesign/core/Banner';
import {Card} from '@astryxdesign/core/Card';
import {Grid} from '@astryxdesign/core/Grid';
import {ProgressBar} from '@astryxdesign/core/ProgressBar';

import {api} from '../api/client';
import type {Usage} from '../api/types';
import {useChat} from '../chat/ChatProvider';
import {ErrorState, Loading, Page, useResource} from '../components/kit';

function Meter({label, used, limit, format = (n: number) => n.toLocaleString()}: {
  label: string;
  used: number;
  limit: number;
  format?: (n: number) => string;
}) {
  const share = limit > 0 ? used / limit : 0;
  return (
    <Card padding={4}>
      <VStack gap={2}>
        <Text type="label" weight="semibold">{label}</Text>
        <Text type="display-3">{format(used)}</Text>
        <ProgressBar label={`${label} used today`} isLabelHidden value={Math.min(used, limit)} max={limit}
          variant={share >= 1 ? 'error' : share >= 0.8 ? 'warning' : 'accent'} />
        <Text type="supporting" color="secondary">{format(Math.max(0, limit - used))} left of {format(limit)}</Text>
      </VStack>
    </Card>
  );
}

export default function UsagePage() {
  const usage = useResource<Usage>(signal => api.get('/api/usage', signal));
  const {messagesLeft, messagesLimit} = useChat();
  const data = usage.data;

  return (
    <Page title="Usage" description="Your own requests, tokens and estimated cost today (UTC), against your limits.">
      {usage.loading && !data ? (
        <Loading label="Loading your usage" />
      ) : usage.error ? (
        <ErrorState error={usage.error} onRetry={() => void usage.reload()} />
      ) : data ? (
        <VStack gap={4}>
          <Text>{data.model} · runs on {data.provider}</Text>
          <Text type="supporting" color="secondary">
            Only one model is offered. When a limit is reached nothing is sent, and no other model is used instead.
          </Text>
          {data.unavailable && <Banner status="error" title="Your usage can't be read right now"
            description="New requests are paused until it can." />}
          {data.limits && data.today ? (
            <Grid columns={{minWidth: 220}} gap={4}>
              <Meter label="Model requests" used={data.today.requests} limit={data.limits.daily_requests} />
              <Meter label="Estimated cost (USD)" used={data.today.cost_usd} limit={data.limits.daily_cost_usd}
                format={n => n.toFixed(4)} />
              <Meter label="Input tokens" used={data.today.input_tokens} limit={data.limits.daily_input_tokens} />
              <Meter label="Output tokens" used={data.today.output_tokens} limit={data.limits.daily_output_tokens} />
            </Grid>
          ) : (
            !data.unavailable && <Banner status="info" title="Per-person daily limits aren't turned on for this app"
              description="The session's message limit and the app's shared limits still apply." />
          )}
          <VStack gap={1}>
            <Heading level={3}>Today</Heading>
            <Text type="supporting">
              Model calls recorded: {data.calls_today}; blocked by a limit or refused by the provider:{' '}
              {data.blocked_today}.
            </Text>
            {messagesLeft != null && messagesLimit != null && (
              <Text type="supporting">This chat session: {messagesLeft} of {messagesLimit} messages left.</Text>
            )}
            <Text type="supporting" color="secondary">The cost is an estimate, not a bill.</Text>
          </VStack>
        </VStack>
      ) : null}
    </Page>
  );
}
