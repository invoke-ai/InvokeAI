import type { CanvasBezierPathContract } from '@workbench/canvas-engine/api';
import type { CanvasEngineHandle } from '@workbench/canvas-operations/react';

import { Menu, Portal } from '@chakra-ui/react';
import { MenuActionItem, MenuContent } from '@platform/ui/Menu';
import { useNotify } from '@workbench/useNotify';
import {
  CopyIcon,
  PaintBucketIcon,
  ScanIcon,
  SquareArrowOutUpRightIcon,
  SquareDashedIcon,
  Trash2Icon,
  WavesIcon,
} from 'lucide-react';
import { useCallback, useMemo } from 'react';
import { useTranslation } from 'react-i18next';

import { useVectorEditSession } from './engineStoreHooks';
import { vectorTraceErrorKey } from './useStructuralCommit';

export interface VectorPathMenuTarget {
  x: number;
  y: number;
  layerId: string;
  path: CanvasBezierPathContract;
  pointIndex: number | null;
}

/** Path actions use the point-tool selection and commit through document history. */
export const VectorPathContextMenu = ({
  engine,
  target,
  onClose,
}: {
  engine: Pick<CanvasEngineHandle, 'layers' | 'interaction'>;
  target: VectorPathMenuTarget | null;
  onClose(): void;
}) => {
  const { t } = useTranslation();
  const notify = useNotify();
  const session = useVectorEditSession(engine);
  const positioning = useMemo(
    () => ({
      getAnchorRect: () => ({ x: target?.x ?? 0, y: target?.y ?? 0, width: 1, height: 1 }),
      placement: 'bottom-start' as const,
    }),
    [target?.x, target?.y]
  );
  const onOpenChange = useCallback(
    ({ open }: { open: boolean }) => {
      if (!open) {
        onClose();
      }
    },
    [onClose]
  );
  if (!target || !session || session.layerId !== target.layerId || session.activePathId !== target.path.id) {
    return null;
  }
  const api = engine.layers.vectorEdit;
  const path = session.paths.find(({ id }) => id === target.path.id);
  if (!path) {
    return null;
  }
  const canFillPath = path.isClosed && path.points.length >= 3;
  const pointIndex = target.pointIndex;
  const canDeletePoint = path === target.path && path.points.length > (path.isClosed ? 3 : 2);
  const label = (key: string) => t(`widgets.layers.vector.${key}`);
  const run = (action: () => void) => () => {
    const live = engine.interaction.get('vectorEditSession');
    if (live && live.layerId === target.layerId && live.activePathId === target.path.id) {
      action();
    }
    onClose();
  };
  return (
    <Menu.Root lazyMount open unmountOnExit positioning={positioning} onOpenChange={onOpenChange}>
      <Portal>
        <Menu.Positioner>
          <MenuContent minW="14rem" py="1">
            <Menu.ItemGroup>
              <Menu.ItemGroupLabel>{label('pathTitle')}</Menu.ItemGroupLabel>
              <MenuActionItem
                value="transform-path"
                icon={ScanIcon}
                label={label('transformPath')}
                onSelect={run(api.transformPath)}
              />
              <MenuActionItem
                value="trace-path"
                icon={WavesIcon}
                label={label('tracePath')}
                disabled={path.points.length < 2}
                onSelect={run(async () => {
                  const errorKey = vectorTraceErrorKey(
                    await engine.layers.traceVectorLayer(target.layerId, target.path.id)
                  );
                  if (errorKey) {
                    notify.error(label(errorKey));
                  }
                })}
              />
              <MenuActionItem
                value="fill-path"
                icon={PaintBucketIcon}
                label={label('fillPath')}
                disabled={!canFillPath}
                onSelect={run(async () => {
                  const errorKey = vectorTraceErrorKey(
                    await engine.layers.fillVectorPath(target.layerId, target.path.id)
                  );
                  if (errorKey) {
                    notify.error(label(errorKey));
                  }
                })}
              />
              <MenuActionItem
                value="create-selection"
                icon={SquareDashedIcon}
                label={label('createSelectionFromPath')}
                disabled={!canFillPath}
                onSelect={run(api.createSelectionFromPath)}
              />
              <MenuActionItem
                value="create-mask"
                icon={PaintBucketIcon}
                label={label('createMaskFromPath')}
                disabled={!canFillPath}
                onSelect={run(async () => {
                  const errorKey = vectorTraceErrorKey(
                    await engine.layers.createMaskFromVectorPath(target.layerId, target.path.id)
                  );
                  if (errorKey) {
                    notify.error(label(errorKey));
                  }
                })}
              />
              <MenuActionItem
                value="extract-path"
                icon={SquareArrowOutUpRightIcon}
                label={label('extractPath')}
                onSelect={run(api.extractPath)}
              />
              <MenuActionItem value="copy-path" icon={CopyIcon} label={label('copy')} onSelect={run(api.copyPath)} />
              <MenuActionItem
                value={pointIndex === null ? 'delete-path' : 'delete-point'}
                icon={Trash2Icon}
                label={label(pointIndex === null ? 'deletePath' : 'deletePoint')}
                tone="danger"
                disabled={pointIndex !== null && !canDeletePoint}
                onSelect={run(() => {
                  if (pointIndex === null) {
                    api.deletePath();
                  } else {
                    const live = engine.interaction.get('vectorEditSession');
                    if (live?.paths.find(({ id }) => id === target.path.id) === target.path) {
                      api.deletePoint(pointIndex);
                    }
                  }
                })}
              />
            </Menu.ItemGroup>
          </MenuContent>
        </Menu.Positioner>
      </Portal>
    </Menu.Root>
  );
};
