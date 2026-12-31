import { useExitPresence } from '@platform/react/useExitRetainedValue';
import { useWhatsNew } from '@workbench/shell/useWhatsNew';
import { lazy, Suspense } from 'react';

const WhatsNewDialog = lazy(() =>
  import('@workbench/shell/WhatsNewDialog').then((module) => ({ default: module.WhatsNewDialog }))
);

/** Load the What's New notes when a new version has not been seen yet, or when the app menu asks for them. */
export const WhatsNewGate = ({ onOpenHotkeys }: { onOpenHotkeys?: () => void }) => {
  const { isOpen } = useWhatsNew();
  // Stays mounted through the close animation instead of vanishing with the open state.
  const dialog = useExitPresence(isOpen);

  return dialog.isMounted ? (
    <Suspense fallback={null}>
      <WhatsNewDialog onExitComplete={dialog.release} onOpenHotkeys={onOpenHotkeys} />
    </Suspense>
  ) : null;
};
