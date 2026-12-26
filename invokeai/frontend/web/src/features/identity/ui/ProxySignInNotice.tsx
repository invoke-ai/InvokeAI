import { dismissProxySignInNotice, reloadForProxySignIn } from '@features/identity/session';
import { ConfirmDialog } from '@platform/ui/ConfirmDialog';
import { useTranslation } from 'react-i18next';

/**
 * Blocks until the person decides: reloading goes through the proxy to its sign-in but discards whatever is not saved in
 * a project, so it never happens unasked.
 */
export const ProxySignInNotice = () => {
  const { t } = useTranslation();

  return (
    <ConfirmDialog
      body={t('auth.proxySignInRequiredBody')}
      cancelLabel={t('auth.proxySignInRequiredLater')}
      confirmLabel={t('auth.proxySignInRequiredAction')}
      isDestructive={false}
      isOpen
      title={t('auth.proxySignInRequiredTitle')}
      onClose={dismissProxySignInNotice}
      onConfirm={reloadForProxySignIn}
    />
  );
};
