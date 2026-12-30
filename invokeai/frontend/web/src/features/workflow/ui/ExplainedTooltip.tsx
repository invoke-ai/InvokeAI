import type { ReactElement, ReactNode } from 'react';

import { Tooltip, type TooltipProps } from '@platform/ui/Tooltip';
import { useId, useMemo } from 'react';

/**
 * A tooltip that explains its trigger to every reader: the explanation is also the trigger's accessible description,
 * open or shut. The trigger must take keyboard focus, so anything but a control needs `tabIndex={0}`. It stays open on
 * scroll: tabbing to a trigger out of view scrolls it into view just after the tooltip opened.
 */
export const ExplainedTooltip = ({
  children,
  content,
  explanation,
  positioning,
}: {
  children: ReactElement;
  content: ReactNode;
  explanation: string;
  positioning?: TooltipProps['positioning'];
}) => {
  const explanationId = useId();
  const describedBy = useMemo(() => ({ 'aria-describedby': explanationId }), [explanationId]);

  return (
    <>
      <Tooltip closeOnScroll={false} content={content} positioning={positioning} triggerProps={describedBy}>
        {children}
      </Tooltip>
      {/* Hidden from the reading order; a referenced element still supplies the description. */}
      <span hidden id={explanationId}>
        {explanation}
      </span>
    </>
  );
};
