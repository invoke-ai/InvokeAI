/** Coalesces bursts of store notifications into one reconcile on the next task. */
export const createDeferredReconciler = (reconcile: () => void) => {
  let timer: ReturnType<typeof setTimeout> | null = null;

  return {
    dispose: () => {
      if (timer !== null) {
        clearTimeout(timer);
        timer = null;
      }
    },
    schedule: () => {
      if (timer !== null) {
        return;
      }

      timer = setTimeout(() => {
        timer = null;
        reconcile();
      }, 0);
    },
  };
};
