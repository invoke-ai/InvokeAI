import { createQueryClient } from '@platform/query/client';
import { onlineManager, type QueryClient, QueryObserver } from '@tanstack/react-query';
import { afterEach, describe, expect, it, vi } from 'vitest';

const cleanups: (() => void)[] = [];

const observeOffline = (backendUrl: string) => {
  const client: QueryClient = createQueryClient(backendUrl);
  client.mount();
  onlineManager.setOnline(false);
  const queryFn = vi.fn(() => Promise.resolve('boards'));
  const observer = new QueryObserver(client, { queryFn, queryKey: ['boards'] });
  const unsubscribe = observer.subscribe(() => {});
  cleanups.push(() => {
    unsubscribe();
    client.clear();
    client.unmount();
  });
  return { observer, queryFn };
};

describe('createQueryClient connectivity', () => {
  afterEach(() => {
    cleanups.splice(0).forEach((cleanup) => cleanup());
    onlineManager.setOnline(true);
  });

  it.each(['http://localhost:9090', 'http://127.0.0.1:9090', 'http://[::1]:9090', 'http://0.0.0.0:9090'])(
    'queries a backend on this machine (%s) while offline',
    async (backendUrl) => {
      const { observer } = observeOffline(backendUrl);

      await vi.waitFor(() => expect(observer.getCurrentResult().data).toBe('boards'));
    }
  );

  it.each(['http://192.168.1.20:9090', 'https://127.example.com', 'https://localhost.example.com'])(
    'waits for the connection before querying a remote backend (%s)',
    async (backendUrl) => {
      const { observer, queryFn } = observeOffline(backendUrl);
      expect(observer.getCurrentResult().fetchStatus).toBe('paused');
      expect(queryFn).not.toHaveBeenCalled();

      onlineManager.setOnline(true);

      await vi.waitFor(() => expect(observer.getCurrentResult().data).toBe('boards'));
    }
  );
});
