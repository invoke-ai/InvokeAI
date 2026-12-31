import { GenerateCanvasCompositingSection } from './GenerateCanvasCompositingSection';

// The Generate form's canvas slots load together, as one chunk.
export { GenerateCanvasRenderSizeControls } from './GenerateCanvasRenderSize';
export { GenerateDenoisingStrengthField, GenerateDenoisingStrengthSummary } from './GenerateDenoisingStrength';

export const GenerateCanvasSections = () => <GenerateCanvasCompositingSection />;
