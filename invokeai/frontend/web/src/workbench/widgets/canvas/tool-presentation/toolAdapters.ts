import type { ToolId } from '@workbench/canvas-engine/api';

import { colorPickerForm } from '@workbench/widgets/canvas/tool-options/colorPickerForm';
import { filterOperationForm } from '@workbench/widgets/canvas/tool-options/FilterOptions';
import { bboxForm, moveForm, transformForm } from '@workbench/widgets/canvas/tool-options/geometryForm';
import { gradientForm } from '@workbench/widgets/canvas/tool-options/GradientOptions';
import { brushForm, eraserForm } from '@workbench/widgets/canvas/tool-options/paintForm';
import { selectObjectOperationForm } from '@workbench/widgets/canvas/tool-options/SamOptions';
import { lassoForm, marqueeForm, maskLassoForm } from '@workbench/widgets/canvas/tool-options/selectionForm';
import { shapeForm } from '@workbench/widgets/canvas/tool-options/ShapeOptions';
import { SplineSettings } from '@workbench/widgets/canvas/tool-options/SplineOptions';
import { textForm } from '@workbench/widgets/canvas/tool-options/textForm';

import type { CanvasOperationKind, OperationPropertyForm, ToolPropertyForm } from './toolFormContracts';

const splineForm: ToolPropertyForm = {
  id: 'spline',
  groups: [{ body: SplineSettings, id: 'spline-points', labelKey: 'widgets.layers.vector.pointsTitle' }],
};

export const TOOL_PRESENTATION_ADAPTERS: Readonly<Record<ToolId, ToolPropertyForm>> = {
  bbox: bboxForm,
  brush: brushForm,
  colorPicker: colorPickerForm,
  eraser: eraserForm,
  gradient: gradientForm,
  lasso: lassoForm,
  maskLasso: maskLassoForm,
  marquee: marqueeForm,
  move: moveForm,
  sam: { groups: [], id: 'sam' },
  shape: shapeForm,
  spline: splineForm,
  text: textForm,
  transform: transformForm,
  view: { groups: [], id: 'view' },
};

export const OPERATION_PRESENTATION_ADAPTERS: Readonly<Record<CanvasOperationKind, OperationPropertyForm>> = {
  filter: filterOperationForm,
  'select-object': selectObjectOperationForm,
};
