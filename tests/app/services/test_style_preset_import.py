import asyncio
import io

from invokeai.app.services.style_preset_records.style_preset_records_common import parse_presets_from_file


class _Upload:
    content_type = "text/csv"

    def __init__(self, data: bytes) -> None:
        self.file = io.BytesIO(data)


def test_csv_import_accepts_utf8_bom() -> None:
    # Spreadsheet apps (Excel in particular) save CSV with a UTF-8 BOM; it must not
    # stick to the first column name and fail validation.
    data = "name,prompt,negative_prompt\nFoo,a cat,blurry\n".encode("utf-8-sig")
    presets = asyncio.run(parse_presets_from_file(_Upload(data)))  # type: ignore[arg-type]
    assert [p.name for p in presets] == ["Foo"]
    assert presets[0].preset_data.positive_prompt == "a cat"
