/**
 * Typed Generate setting commands for the command palette. Kept apart from `settings` so the palette's lazy chunk, not
 * the editor's boot graph, carries them.
 */
export {
  describeGenerateSettingCommands,
  getAddableConcepts,
  resolveAddConceptCommand,
  resolveGenerateSettingCommand,
  type GenerateSettingCommandContext,
  type GenerateSettingCommandId,
  type GenerateSettingCommandResolution,
  type GenerateSettingCommandState,
} from './core/settingCommands';
