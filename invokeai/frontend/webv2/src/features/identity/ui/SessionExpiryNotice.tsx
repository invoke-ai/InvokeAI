import { getAuthSession, subscribeAuthSession, useAuthSession, watchSessionExpiry } from '@features/identity/session';
import { useMountEffect } from '@platform/react/useMountEffect';
import { createActionToast } from '@platform/ui/toaster';
import i18next from 'i18next';
import { lazy, Suspense } from 'react';

const loadProxySignInNotice = () => import('./ProxySignInNotice');
const ProxySignInNotice = lazy(() => loadProxySignInNotice().then((module) => ({ default: module.ProxySignInNotice })));

/**
 * Warns a few minutes before the signed-in session would end. The backend renews it on every change the user makes, so
 * only an idle session gets this close; the warning closes itself once a renewal or sign-out makes it moot.
 */
export const SessionExpiryNotice = () => {
  useMountEffect(() =>
    watchSessionExpiry(({ expiresAt, signal }) => {
      createActionToast({
        actions: [],
        description: i18next.t('auth.sessionEndingDescription', {
          time: new Intl.DateTimeFormat(i18next.resolvedLanguage, { timeStyle: 'short' }).format(expiresAt),
        }),
        duration: Number.POSITIVE_INFINITY,
        signal,
        title: i18next.t('auth.sessionEndingTitle'),
        type: 'warning',
      });
    })
  );

  return null;
};

/** Shows the notice when the proxy asks for a new sign-in; the initial graph does not carry it. */
export const ProxySignInGate = () => {
  const { proxySignInRequired } = useAuthSession();

  // Once the proxy's session has ended it blocks every request, this notice's own chunk included, so proxy
  // deployments fetch it while the proxy still lets requests through. The mode is known only after the session resolves.
  useMountEffect(() => {
    const preload = (): boolean => {
      if (!getAuthSession().proxyAuthEnabled) {
        return false;
      }

      void loadProxySignInNotice();

      return true;
    };

    if (preload()) {
      return undefined;
    }

    const unsubscribe = subscribeAuthSession(() => {
      if (preload()) {
        unsubscribe();
      }
    });

    return unsubscribe;
  });

  return proxySignInRequired ? (
    <Suspense fallback={null}>
      <ProxySignInNotice />
    </Suspense>
  ) : null;
};
