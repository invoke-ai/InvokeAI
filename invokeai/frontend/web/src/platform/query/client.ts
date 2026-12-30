import { getBackendSocketUrl } from '@platform/transport/http';
import { QueryClient } from '@tanstack/react-query';

const LOOPBACK_HOSTNAME = /^(localhost|0\.0\.0\.0|127(\.\d{1,3}){3}|\[::1\])$/;

export const createQueryClient = (backendUrl: string): QueryClient =>
  new QueryClient({
    defaultOptions: {
      queries: {
        // Browsers report offline when the machine has no network, but a backend on it still answers.
        networkMode: LOOPBACK_HOSTNAME.test(new URL(backendUrl).hostname) ? 'always' : 'online',
        refetchOnWindowFocus: false,
        retry: 1,
        staleTime: 5_000,
      },
    },
  });

/** Features own keys/options; React and realtime runtimes share this client. */
export const queryClient = createQueryClient(getBackendSocketUrl());
