import { HStack, Spinner, Switch, Text } from '@chakra-ui/react';
import { updateUserDirectorySearch, userDirectorySearchSettingOptions } from '@features/identity/people';
import { getApiErrorMessage } from '@platform/transport/http';
import { Button } from '@platform/ui/Button';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { useCallback, useState } from 'react';
import { useTranslation } from 'react-i18next';

/** `user_directory_search` is admin-only server configuration that applies at once; the catalog shows it only to them. */
export const UserDirectorySearchSettings = () => {
  const { t } = useTranslation();
  const queryClient = useQueryClient();
  const settingQuery = useQuery(userDirectorySearchSettingOptions());
  const [saving, setSaving] = useState(false);
  const [saveError, setSaveError] = useState<string | null>(null);
  const handleCheckedChange = useCallback(
    async ({ checked }: { checked: boolean }) => {
      setSaving(true);
      setSaveError(null);
      try {
        await updateUserDirectorySearch(queryClient, checked);
      } catch (failure: unknown) {
        setSaveError(getApiErrorMessage(failure, t('settings.userDirectorySearch.saveFailed')));
      } finally {
        setSaving(false);
      }
    },
    [queryClient, t]
  );
  const handleRetry = useCallback(() => void settingQuery.refetch(), [settingQuery]);

  if (settingQuery.isPending) {
    return <Spinner size="lg" />;
  }

  if (settingQuery.isError) {
    return (
      <HStack gap="2">
        <Text color="fg.error" fontSize="md" role="alert">
          {t('settings.userDirectorySearch.readFailed')}
        </Text>
        <Button loading={settingQuery.isFetching} size="sm" variant="surface" onClick={handleRetry}>
          {t('common.retry')}
        </Button>
      </HStack>
    );
  }

  return (
    <>
      <Switch.Root checked={settingQuery.data} disabled={saving} size="sm" onCheckedChange={handleCheckedChange}>
        <Switch.HiddenInput />
        <Switch.Control>
          <Switch.Thumb />
        </Switch.Control>
        <Switch.Label fontSize="md">{t('settings.userDirectorySearch.switchLabel')}</Switch.Label>
      </Switch.Root>
      {saveError ? (
        <Text color="fg.error" fontSize="md" role="alert">
          {saveError}
        </Text>
      ) : null}
    </>
  );
};
