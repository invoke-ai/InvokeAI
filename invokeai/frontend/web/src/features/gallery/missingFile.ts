// Own entry, apart from `utility`: the notice brings Chakra, i18n and platform controls, which `utility`'s importers
// (lazy boundaries included) must not pay for. Load it lazily where it is not always shown.
export { GalleryMissingFileNotice } from './ui/GalleryMissingFile';
