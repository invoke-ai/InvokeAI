import { Icon } from '@chakra-ui/react';
import { IconButton } from '@platform/ui/Button';
import { Tooltip } from '@platform/ui/Tooltip';
import { InfoIcon } from 'lucide-react';
import { useCallback, useId, useState } from 'react';

/**
 * A small "i" beside a label, for advice worth reading before filling the field. It opens on hover, focus and press,
 * closes with Escape, and does not depend on the feature hints setting.
 */
export const InfoTip = ({ content, label }: { content: string; label: string }) => {
  const [open, setOpen] = useState(false);
  const descriptionId = useId();
  const handleOpenChange = useCallback((details: { open: boolean }) => setOpen(details.open), []);
  // A press opens rather than toggles: touch has no hover, and a mouse press lands on an already open tip.
  const show = useCallback(() => setOpen(true), []);

  return (
    <Tooltip
      closeOnClick={false}
      closeOnPointerDown={false}
      // Tab scrolls a hidden icon into view, and that scroll must not close the tip it just opened.
      closeOnScroll={false}
      content={content}
      interactive
      open={open}
      openDelay={150}
      onOpenChange={handleOpenChange}
    >
      {/* The negative margin keeps the target size without making the label row taller. */}
      <IconButton
        aria-describedby={descriptionId}
        aria-label={label}
        color="fg.muted"
        my="-1"
        size="xs"
        variant="ghost"
        onClick={show}
      >
        <Icon as={InfoIcon} boxSize="3" />
        {/* The tip's own content exists only while open, so a hidden copy describes the button. */}
        <span hidden id={descriptionId}>
          {content}
        </span>
      </IconButton>
    </Tooltip>
  );
};
