import type { ReactNode } from 'react';

import { Alert, Flex, Heading, Stack, Text } from '@chakra-ui/react';
import { InvokeMark } from '@platform/ui/InvokeMark';

/** Auth screens live outside workbench providers and rely only on semantic tokens. */
export const AuthScreen = ({
  children,
  footer,
  subtitle,
  title,
}: {
  children: ReactNode;
  footer?: ReactNode;
  subtitle: string;
  title: string;
}) => (
  // The dot grid colors its dots through `color`, so the content restores the foreground color.
  <Flex align="center" justify="center" layerStyle="dotGrid" minH="100dvh" p="6">
    <Stack color="fg" gap="6" maxW="sm" w="full">
      <Stack align="center" gap="4">
        <InvokeMark />
        <Stack align="center" gap="1">
          <Heading fontSize="2xl" fontWeight="700">
            {title}
          </Heading>
          <Text color="fg.muted" fontSize="lg" textAlign="center">
            {subtitle}
          </Text>
        </Stack>
      </Stack>
      <Stack bg="bg.subtle" borderColor="border.subtle" borderWidth="1px" gap="4" p="6" rounded="xl" shadow="lg">
        {children}
      </Stack>
      {footer ? (
        <Text color="fg.subtle" fontSize="md" textAlign="center">
          {footer}
        </Text>
      ) : null}
    </Stack>
  </Flex>
);

const focusElement = (element: HTMLElement | null): void => element?.focus();

/**
 * Inline notice on the auth screens. Errors are announced at once (`alert`); the rest wait their turn (`status`).
 * `focusOnMount` is for a screen that switched to a view without a form, so focus does not fall to the page body.
 */
export const AuthFormAlert = ({
  focusOnMount = false,
  message,
  tone,
}: {
  focusOnMount?: boolean;
  message: string;
  tone: 'error' | 'info' | 'warning';
}) => (
  <Alert.Root
    borderRadius="md"
    ref={focusOnMount ? focusElement : undefined}
    role={tone === 'error' ? 'alert' : 'status'}
    status={tone}
    tabIndex={focusOnMount ? -1 : undefined}
  >
    <Alert.Indicator />
    <Alert.Title fontSize="md">{message}</Alert.Title>
  </Alert.Root>
);
