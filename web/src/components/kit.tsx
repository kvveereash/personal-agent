// What every page shares: loading a resource (no automatic retry: the person retries), the page frame the prototype's
// Memory and Tasks views use (a Layout with a heading), and the error states for the statuses the API returns.

import {useCallback, useEffect, useRef, useState, type ReactNode} from 'react';
import {VStack, HStack, StackItem, Layout, LayoutContent} from '@astryxdesign/core/Layout';
import {Text, Heading} from '@astryxdesign/core/Text';
import {Banner} from '@astryxdesign/core/Banner';
import {Button} from '@astryxdesign/core/Button';
import {Spinner} from '@astryxdesign/core/Spinner';
import {Center} from '@astryxdesign/core/Center';

import {ApiError, messageOf} from '../api/client';

export interface Resource<T> {
  data: T | null;
  error: ApiError | null;
  loading: boolean;
  reload: () => Promise<void>;
}

/** GET something when the page opens (and when `key` changes). Errors are kept, never retried on their own. */
export function useResource<T>(load: (signal: AbortSignal) => Promise<T>, key: unknown = null): Resource<T> {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<ApiError | null>(null);
  const [loading, setLoading] = useState(true);
  const loader = useRef(load);
  useEffect(() => {
    loader.current = load; // the newest loader, for the next reload (runs before the effect below)
  });
  const controller = useRef<AbortController | null>(null);

  const reload = useCallback(async () => {
    controller.current?.abort();
    const current = new AbortController();
    controller.current = current;
    setLoading(true);
    try {
      const value = await loader.current(current.signal);
      if (!current.signal.aborted) {
        setData(value);
        setError(null);
      }
    } catch (cause) {
      if (current.signal.aborted) return;
      setError(cause instanceof ApiError ? cause : new ApiError(0, 'error', messageOf(cause)));
    } finally {
      if (!current.signal.aborted) setLoading(false);
    }
  }, []);

  useEffect(() => {
    void reload();
    return () => controller.current?.abort();
  }, [reload, key]);

  return {data, error, loading, reload};
}

export function Page({title, description, actions, width = 960, children}: {
  title: string;
  description?: ReactNode;
  actions?: ReactNode;
  width?: number;
  children: ReactNode;
}) {
  return (
    <Layout
      height="fill"
      contentWidth={width}
      content={
        <LayoutContent padding={6}>
          <VStack gap={5}>
            <HStack gap={3} vAlign="end" wrap="wrap">
              <StackItem size="fill">
                <VStack gap={1}>
                  <Heading level={1}>{title}</Heading>
                  {description && <Text type="supporting" color="secondary">{description}</Text>}
                </VStack>
              </StackItem>
              {actions}
            </HStack>
            {children}
          </VStack>
        </LayoutContent>
      }
    />
  );
}

export function Loading({label}: {label: string}) {
  return (
    <Center axis="both" padding={6}>
      <Spinner size="md" aria-label={label} />
    </Center>
  );
}

/** An error from the API, in the backend's own words, with a way to try again by hand. */
export function ErrorState({error, onRetry, title}: {error: ApiError | null; onRetry?: () => void; title?: string}) {
  if (!error) return null;
  const heading =
    title ??
    (error.status === 404
      ? 'Not found'
      : error.status === 409
        ? "That can't be done right now"
        : error.status === 503
          ? 'Not available right now'
          : error.status === 403
            ? 'Not allowed'
            : 'Something went wrong');
  return (
    <Banner
      status={error.status === 409 ? 'warning' : 'error'}
      title={heading}
      description={error.message}
      endContent={onRetry ? <Button label="Try again" variant="secondary" size="sm" onClick={onRetry} /> : undefined}
    />
  );
}

/** Runs one action (a write) and keeps its outcome for the page. One click, one request: never repeated. */
export function useAction() {
  const [pending, setPending] = useState<string | null>(null);
  const [error, setError] = useState<ApiError | null>(null);
  const run = useCallback(async <T,>(name: string, action: () => Promise<T>): Promise<T | undefined> => {
    setPending(name);
    setError(null);
    try {
      return await action();
    } catch (cause) {
      setError(cause instanceof ApiError ? cause : new ApiError(0, 'error', messageOf(cause)));
      return undefined;
    } finally {
      setPending(null);
    }
  }, []);
  return {pending, error, run, clearError: () => setError(null)};
}

export function when(value: string | null | undefined): string {
  if (!value) return '';
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? value : date.toLocaleString();
}
