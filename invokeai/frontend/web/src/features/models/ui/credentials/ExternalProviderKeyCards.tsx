import type { ExternalProviderConfig } from '@features/models/data/api';
/* eslint-disable react-perf/jsx-no-jsx-as-prop, react-perf/jsx-no-new-array-as-prop, react-perf/jsx-no-new-function-as-prop, react-perf/jsx-no-new-object-as-prop */
import type { ElementType } from 'react';

import { HStack, Input, Stack, Switch, Text } from '@chakra-ui/react';
import {
  clearExternalProviderConfig,
  ensureExternalProvidersLoaded,
  saveExternalProviderConfig,
  useExternalProvidersSelector,
} from '@features/models/data/externalProvidersStore';
import { refreshInstalls } from '@features/models/data/installsStore';
import { refreshStartersIfLoaded } from '@features/models/data/startersStore';
import { KeyCardShell } from '@features/models/ui/credentials/KeyCardShell';
import { clearHighlightedProvider, useModelsUiSelector } from '@features/models/ui/uiStore';
import { useMountEffect } from '@platform/react/useMountEffect';
import { useScopedAction } from '@platform/react/useScopedAction';
import { assertAccountScopeCurrent, type AccountScope } from '@platform/state/accountLifecycle';
import { ApiError, getApiErrorMessage } from '@platform/transport/http';
import { Button } from '@platform/ui';
import { AlibabaCloudIcon, ByteDanceIcon, GoogleGeminiIcon } from '@platform/ui/VendoredIcon';
import { BotIcon, CloudIcon, HexagonIcon } from 'lucide-react';
import { useCallback, useId, useState } from 'react';
import { useTranslation } from 'react-i18next';

/** Icon and key-shape hint for providers Invoke ships; names and descriptions come from the catalog. */
interface ProviderPresentation {
  icon: ElementType;
  /** Literal key-shape hint; `placeholderKey` (an i18n key) wins when set. */
  placeholder?: string;
  placeholderKey?: string;
}

const EXTERNAL_PROVIDER_PRESENTATION: Record<string, ProviderPresentation> = {
  alibabacloud: { icon: AlibabaCloudIcon, placeholder: 'sk-…' },
  atlascloud: { icon: CloudIcon },
  gemini: { icon: GoogleGeminiIcon, placeholder: 'AIza…' },
  minimax: { icon: CloudIcon },
  openai: { icon: BotIcon, placeholder: 'sk-…' },
  seedream: { icon: ByteDanceIcon, placeholderKey: 'models.bytePlusApiKeyPlaceholder' },
};

const FALLBACK_PRESENTATION: ProviderPresentation = { icon: HexagonIcon };

/** One key card per provider the backend reports, from the shared store. */
export const ExternalProviderKeyCards = ({ onError }: { onError: (title: string, message: string) => void }) => {
  const { t } = useTranslation();
  const configs = useExternalProvidersSelector((snapshot) => snapshot.configs);
  const highlightProviderId = useModelsUiSelector((snapshot) => snapshot.highlightProviderId);
  const loadError = useExternalProvidersSelector((snapshot) => snapshot.error);
  const status = useExternalProvidersSelector((snapshot) => snapshot.status);

  useMountEffect(() => {
    ensureExternalProvidersLoaded().catch(() => {
      // The snapshot records the failure; rendered inline below.
    });
  });

  // Only a settled failure renders as an error — a retry in flight after a remount shows nothing rather than the
  // previous attempt's stale message.
  if (status === 'error') {
    return (
      <Text color="fg.error" fontSize="xs">
        {t('models.externalProvidersUnavailable', { error: loadError ?? t('models.failedToLoadExternalProviders') })}
      </Text>
    );
  }

  // Show an explicit no-provider state after loading; suppress loading flicker.
  if (status === 'loaded' && (configs ?? []).length === 0) {
    return (
      <Text color="fg.subtle" fontSize="xs">
        {t('models.noExternalProviders')}
      </Text>
    );
  }

  return (
    <>
      {(configs ?? []).map((config) => {
        const presentation = EXTERNAL_PROVIDER_PRESENTATION[config.provider_id] ?? FALLBACK_PRESENTATION;
        const title = config.name || config.provider_id;
        const placeholder = presentation.placeholderKey
          ? t(presentation.placeholderKey)
          : (presentation.placeholder ?? t('models.apiKey'));

        return (
          <ExternalProviderKeyCard
            config={config}
            key={config.provider_id}
            description={config.description || t('models.externalProviderKeyDescription')}
            icon={presentation.icon}
            isHighlighted={config.provider_id === highlightProviderId}
            placeholder={placeholder}
            title={title}
            onError={(message) => onError(title, message)}
          />
        );
      })}
    </>
  );
};

const ExternalProviderKeyCard = ({
  config,
  description,
  icon,
  isHighlighted,
  onError,
  placeholder,
  title,
}: {
  config: ExternalProviderConfig;
  description: string;
  icon: ElementType;
  isHighlighted: boolean;
  onError: (message: string) => void;
  placeholder: string;
  title: string;
}) => {
  const { t } = useTranslation();
  // Consume the reveal request once; keep the highlight local until the Keys tab unmounts.
  const [isRevealed, setIsRevealed] = useState(false);
  // A callback ref rather than an effect: the provider list loads async, so the card can mount well after the request,
  // and this fires exactly when the node to scroll finally exists.
  const revealRef = useCallback(
    (node: HTMLDivElement | null) => {
      if (!node || !isHighlighted) {
        return;
      }

      node.scrollIntoView({ block: 'nearest' });
      setIsRevealed(true);
      clearHighlightedProvider();
    },
    [isHighlighted]
  );
  const [apiKeyDraft, setApiKeyDraft] = useState('');
  const [baseUrlDraft, setBaseUrlDraft] = useState(config.base_url ?? '');
  const [overrideBaseUrl, setOverrideBaseUrl] = useState(config.requires_base_url || config.base_url !== null);
  const { isBusy, run } = useScopedAction();

  const hasApiKeyDraft = apiKeyDraft.trim().length > 0;
  const hasBaseUrlChange = overrideBaseUrl ? baseUrlDraft.trim() !== (config.base_url ?? '') : config.base_url !== null;

  // The server validates the URL; its reason belongs beside the field, not in a toast.
  const [baseUrlError, setBaseUrlError] = useState<string | null>(null);
  const baseUrlErrorId = useId();
  // A stored override the server now rejects shows even with the field collapsed.
  const shownBaseUrlError = baseUrlError ?? config.base_url_error;

  const runProviderAction = (
    action: () => Promise<ExternalProviderConfig>,
    onSuccess?: (next: ExternalProviderConfig, owner: AccountScope) => void,
    isBaseUrlChange = false
  ): Promise<boolean> =>
    run(
      async (owner) => {
        setBaseUrlError(null);
        const nextConfig = await action();

        assertAccountScopeCurrent(owner);
        setApiKeyDraft('');
        setBaseUrlDraft(nextConfig.base_url ?? '');
        setOverrideBaseUrl(nextConfig.requires_base_url || nextConfig.base_url !== null);
        onSuccess?.(nextConfig, owner);
      },
      (_message, error) => {
        const message = getApiErrorMessage(error, t('common.somethingWentWrong'));

        if (isBaseUrlChange && error instanceof ApiError && error.status === 400) {
          setBaseUrlError(message);
        } else {
          onError(message);
        }
      }
    );

  const handleSave = async () => {
    const apiKey = apiKeyDraft.trim();
    const baseUrl = baseUrlDraft.trim();
    const nextConfig: { api_key?: string; base_url?: string | null } = {};

    if (apiKey.length > 0) {
      nextConfig.api_key = apiKey;
    }

    if (!overrideBaseUrl && config.base_url !== null) {
      nextConfig.base_url = '';
    } else if (overrideBaseUrl && baseUrl !== (config.base_url ?? '')) {
      nextConfig.base_url = baseUrl;
    }

    if (!nextConfig.api_key && nextConfig.base_url === undefined) {
      return;
    }

    const apiKeyWasSet = nextConfig.api_key !== undefined;

    await runProviderAction(
      () => saveExternalProviderConfig(config.provider_id, nextConfig),
      (next, owner) => {
        if (apiKeyWasSet && next.api_key_configured) {
          // The backend queues this provider's external starter models on key-set; pull the new jobs and refresh
          // starters so its rows flip to Installed without an app restart.
          void refreshInstalls(owner);
          refreshStartersIfLoaded();
        }
      },
      nextConfig.base_url !== undefined
    );
  };

  const canClear = (config.requires_api_key && config.api_key_configured) || config.base_url !== null;
  const baseUrlMissing = config.requires_base_url && config.base_url === null;
  const status = baseUrlMissing
    ? { label: t('models.keyStatus.baseUrlMissing'), palette: 'orange' }
    : !config.requires_api_key
      ? { label: t('models.keyStatus.notNeeded'), palette: 'green' }
      : config.api_key_configured
        ? { label: t('models.keyStatus.configured'), palette: 'green' }
        : { label: t('models.keyStatus.unknown'), palette: 'gray' };

  return (
    <KeyCardShell
      ref={revealRef}
      description={description}
      icon={icon}
      isHighlighted={isRevealed}
      status={status}
      title={title}
    >
      <Stack gap="2">
        {config.requires_api_key ? (
          <HStack gap="1.5">
            <Input
              aria-label={t('models.apiKeyFor', { title })}
              disabled={isBusy}
              placeholder={config.api_key_configured ? t('models.apiKeyConfigured') : placeholder}
              type="password"
              value={apiKeyDraft}
              onChange={(event) => setApiKeyDraft(event.currentTarget.value)}
              onKeyDown={(event) => {
                if (event.key === 'Enter') {
                  event.preventDefault();
                  void handleSave();
                }
              }}
            />
          </HStack>
        ) : null}
        {config.requires_base_url ? null : (
          <Switch.Root
            checked={overrideBaseUrl}
            disabled={isBusy}
            onCheckedChange={(event) => {
              const checked = event.checked === true;

              setOverrideBaseUrl(checked);
              setBaseUrlError(null);

              if (!checked) {
                setBaseUrlDraft('');
              }
            }}
          >
            <Switch.HiddenInput />
            <Switch.Control _checked={{ bg: 'accent.solid' }}>
              <Switch.Thumb />
            </Switch.Control>
            <Switch.Label color="fg.muted" fontSize="xs">
              {t('models.overrideBaseUrl')}
            </Switch.Label>
          </Switch.Root>
        )}
        {overrideBaseUrl ? (
          <Input
            aria-describedby={shownBaseUrlError ? baseUrlErrorId : undefined}
            aria-label={t('models.baseUrlFor', { title })}
            disabled={isBusy}
            aria-invalid={shownBaseUrlError !== null}
            placeholder={config.default_base_url ?? t('models.baseUrlRequired')}
            value={baseUrlDraft}
            onChange={(event) => {
              setBaseUrlDraft(event.currentTarget.value);
              setBaseUrlError(null);
            }}
            onKeyDown={(event) => {
              if (event.key === 'Enter') {
                event.preventDefault();
                void handleSave();
              }
            }}
          />
        ) : null}
        {shownBaseUrlError ? (
          <Text color="fg.error" fontSize="xs" id={baseUrlErrorId} role="alert">
            {shownBaseUrlError}
          </Text>
        ) : null}
      </Stack>

      <HStack gap="1.5">
        <Button
          disabled={(!hasApiKeyDraft && !hasBaseUrlChange) || isBusy}
          loading={isBusy}
          variant="solid"
          onClick={() => void handleSave()}
        >
          {t('common.save')}
        </Button>
        {canClear ? (
          <Button
            disabled={isBusy}
            size="lg"
            variant="ghost"
            onClick={() => void runProviderAction(() => clearExternalProviderConfig(config.provider_id))}
          >
            {t('common.clear')}
          </Button>
        ) : null}
      </HStack>
    </KeyCardShell>
  );
};
