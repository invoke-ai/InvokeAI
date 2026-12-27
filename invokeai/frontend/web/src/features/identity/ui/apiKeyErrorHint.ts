import { ApiError } from '@platform/transport/http';

/** Never render a raw credential-management response, exception message or header. */
export const apiKeyErrorHint = (error: unknown) => {
  if (!(error instanceof ApiError)) {
    return null;
  }
  switch (error.status) {
    case 401:
      return 'users.apiKeys.errorSession';
    case 403:
      return 'users.apiKeys.errorForbidden';
    case 404:
      return 'users.apiKeys.errorMissing';
    case 503:
      return 'users.apiKeys.errorUnavailable';
    default:
      return null;
  }
};
