"""Artist triggers in a MOSS-Image prompt, against ComfyUI-MossTard's syntax and the verbatim-prompt rule."""

import json

import pytest

from invokeai.backend.moss_image.engram_triggers import FuzzyEngramIndex
from invokeai.backend.moss_image.layout import MossImageLayoutRegion, build_moss_image_layout_prompt
from tests.backend.moss_image.engram_fixtures import ARTISTS, COUNTS


@pytest.fixture(scope="module")
def index() -> FuzzyEngramIndex:
    return FuzzyEngramIndex(ARTISTS, COUNTS)


def _triggers(index: FuzzyEngramIndex, prompt: str) -> tuple[str, list[tuple[str, float]]]:
    """The cleaned prompt and `(name, weight)` per artist, the table's `by ` left off the names to read them easily."""
    cleaned, artists = index.tokenize_prompt(prompt)
    return cleaned, [(artist.name.removeprefix("by "), artist.weight) for artist in artists]


class TestSyntaxes:
    @pytest.mark.parametrize(
        ("prompt", "name", "weight"),
        [
            ("by wlop", "wlop", 1.0),
            ("By WLOP", "wlop", 1.0),
            ("@wlop", "wlop", 1.0),
            ("wlop:0.7", "wlop", 0.7),
            ("by chen bin:1.3", "chen bin", 1.3),
            ("(by mika pikazo:0.8)", "mika pikazo", 0.8),
            ("(@wlop:1.4)", "wlop", 1.4),
            ("<artist:wlop>", "wlop", 1.0),
            ("<engram:chen bin:0.5>", "chen bin", 0.5),
            ("<artist: wlop : 1.2 >", "wlop", 1.2),
            ("chen bin", "chen bin", 1.0),
            ("(mika pikazo:0.7)", "mika pikazo", 0.7),
            ("artist: wlop", "wlop", 1.0),
        ],
    )
    def test_each_trigger_alone_names_its_artist_and_leaves_an_empty_prompt(
        self, index: FuzzyEngramIndex, prompt: str, name: str, weight: float
    ) -> None:
        assert _triggers(index, prompt) == ("", [(name, weight)])

    def test_a_typo_in_an_explicit_name_still_resolves_but_a_bare_one_must_be_closer(self, index) -> None:
        assert _triggers(index, "by mika pikaso")[1] == [("mika pikazo", 1.0)]
        assert _triggers(index, "@wlp")[1] == [("wlop", 1.0)]
        # Bare names resolve only on near-exact matches of long names.
        assert _triggers(index, "mika pikaso")[1] == [("mika pikazo", 1.0)]
        assert _triggers(index, "wlp") == ("wlp", [])

    def test_a_parenthetical_handle_resolves_bare_but_the_prefix_before_it_only_after_by(self, index) -> None:
        assert _triggers(index, "askzy")[1] == [("ask (askzy)", 1.0)]
        assert _triggers(index, "by ask")[1] == [("ask (askzy)", 1.0)]
        # `smile (qd4nsvik)` must never turn the tag `smile` into an artist.
        assert _triggers(index, "smile, 1girl") == ("smile, 1girl", [])
        assert _triggers(index, "by smile (qd4nsvik)")[1] == [("smile (qd4nsvik)", 1.0)]

    @pytest.mark.parametrize("tag", ["masterpiece", "1girl", "solo", "white background", "long hair", "blue eyes"])
    def test_stopwords_never_resolve_as_bare_artists(self, index: FuzzyEngramIndex, tag: str) -> None:
        assert _triggers(index, f"{tag}, a cat") == (f"{tag}, a cat", [])

    def test_weight_zero_removes_the_trigger_and_applies_nothing(self, index) -> None:
        assert _triggers(index, "a cat, by wlop:0, by chen bin") == ("a cat", [("chen bin", 1.0)])

    def test_the_first_mention_wins_in_the_references_order_and_every_mention_leaves_the_prompt(self, index) -> None:
        # Angle tags, then `(@..)` and `(by ..)`, then comma segments, as ComfyUI-MossTard scans them.
        assert _triggers(index, "by wlop:0.5, a cat, @wlop:1.5") == ("a cat", [("wlop", 0.5)])
        assert _triggers(index, "by wlop:0.5, a cat, <artist:wlop:1.5>") == ("a cat", [("wlop", 1.5)])


class TestRemovalLeavesTheRestVerbatim:
    @pytest.mark.parametrize(
        ("prompt", "expected"),
        [
            ("by wlop, a cat", "a cat"),
            ("a cat, by wlop", "a cat"),
            ("a cat, by wlop, a dog", "a cat, a dog"),
            ("a cat,by wlop,a dog", "a cat,a dog"),
            ("a cat, by wlop,", "a cat,"),
            ("by wlop, by chen bin, a cat", "a cat"),
            ("a cat, by wlop, by chen bin", "a cat"),
            ("a cat, by wlop, a dog, @chen bin, a bird", "a cat, a dog, a bird"),
            ("by wlop", ""),
            ("by wlop, by chen bin", ""),
            ("by wlop,", ""),
        ],
    )
    def test_commas_between_segments(self, index: FuzzyEngramIndex, prompt: str, expected: str) -> None:
        assert index.tokenize_prompt(prompt)[0] == expected

    @pytest.mark.parametrize(
        ("prompt", "expected"),
        [
            ("a cat\nby wlop\na dog", "a cat\na dog"),
            ("by wlop\na cat\n\n  a dog  \n", "a cat\n\n  a dog  \n"),
            ("a cat\r\nby wlop\r\na dog", "a cat\r\na dog"),
            (
                "a cat  and   a dog\nby wlop, sunset\n\nsecond   paragraph",
                "a cat  and   a dog\nsunset\n\nsecond   paragraph",
            ),
            ("a cat\nby wlop", "a cat"),
            ("a cat\nby wlop\n", "a cat\n"),
            ("by wlop\n", ""),
        ],
    )
    def test_line_breaks_and_spacing_outside_the_match_survive(
        self, index: FuzzyEngramIndex, prompt: str, expected: str
    ) -> None:
        assert index.tokenize_prompt(prompt)[0] == expected

    @pytest.mark.parametrize(
        ("prompt", "expected"),
        [
            ("a <artist:wlop> cat", "a cat"),
            ("a cat <artist:wlop>", "a cat"),
            ("<artist:wlop> a cat", "a cat"),
            ("a cat, <artist:wlop>, a dog", "a cat, a dog"),
            ("a cat (@wlop:1.2) in the rain", "a cat in the rain"),
            ("(by wlop:1.2) a cat, (@chen bin:0.8) rain", "a cat, rain"),
            ("a cat <artist:wlop><artist:chen bin> sits", "a cat sits"),
        ],
    )
    def test_inline_tags_leave_with_one_adjacent_space(
        self, index: FuzzyEngramIndex, prompt: str, expected: str
    ) -> None:
        assert index.tokenize_prompt(prompt)[0] == expected

    @pytest.mark.parametrize(
        "prompt",
        [
            "a cat, a dog",
            "A  woman\n\nin a field,   at dusk, ",
            "  leading and trailing  \n",
            "<artist:nobody at all> and (@nobody:1.0)",
            "by nobody at all, @zzzzqq",
            "",
            "   \n ",
        ],
    )
    def test_a_prompt_without_a_match_comes_back_unchanged(self, index: FuzzyEngramIndex, prompt: str) -> None:
        cleaned, artists = index.tokenize_prompt(prompt)
        assert cleaned == prompt
        assert artists == []

    @pytest.mark.parametrize("separator", ["\v", "\f", "\x1c", "\x1d", "\x1e", "\x85", "\u2028", "\u2029"])
    def test_every_line_boundary_of_splitlines_separates_lines_and_survives(
        self, index: FuzzyEngramIndex, separator: str
    ) -> None:
        assert index.tokenize_prompt(f"a cat{separator}by wlop{separator}a dog")[0] == f"a cat{separator}a dog"

    def test_a_marker_character_in_the_prompt_is_left_alone(self, index: FuzzyEngramIndex) -> None:
        assert index.tokenize_prompt("a \ue000 cat, by wlop")[0] == "a \ue000 cat"


def test_matches_report_their_kind_and_the_text_that_matched(index: FuzzyEngramIndex) -> None:
    _, artists = index.tokenize_prompt("by wlop, askzy, <artist:chen bn>")

    assert [(a.name, a.match_kind, a.raw) for a in artists] == [
        ("by chen bin", "fuzzy", "<artist:chen bn>"),
        ("by wlop", "exact", "by wlop"),
        ("by ask (askzy)", "handle", "askzy"),
    ]


class TestLayoutPrompts:
    """The prompt the encoder gets from `moss_image_layout_prompt` is JSON: triggers live in its captions only."""

    @staticmethod
    def _layout(summary: str, *captions: str, text: str = "sale by wlop") -> str:
        regions = [
            MossImageLayoutRegion(kind="object", caption=caption, bbox=[119, 10, 300, 200]) for caption in captions
        ]
        regions.append(MossImageLayoutRegion(kind="text", caption="red letters", text=text, bbox=[0, 0, 119, 50]))
        return build_moss_image_layout_prompt(summary, regions, 512, 512)

    def test_triggers_at_the_start_and_end_of_the_summary_caption_leave_valid_json(self, index) -> None:
        for summary, kept in [("a cat, by wlop", "a cat"), ("by wlop, a cat", "a cat"), ("by wlop", "")]:
            prompt = self._layout(summary, "a tree")

            cleaned, artists = index.tokenize_prompt(prompt)

            assert [a.name for a in artists] == ["by wlop"]
            assert cleaned == prompt.replace(json.dumps(summary), json.dumps(kept))
            assert json.loads(cleaned)["summary"]["caption"] == kept

    def test_a_region_caption_is_read_too_and_artists_merge_in_document_order_first_mention_winning(
        self, index
    ) -> None:
        prompt = self._layout("by chen bin:0.5, a cat", "a tree, by wlop", "by chen bin:1.5, a rock")

        cleaned, artists = index.tokenize_prompt(prompt)

        assert [(a.name, a.weight) for a in artists] == [("by chen bin", 0.5), ("by wlop", 1.0)]
        document = json.loads(cleaned)
        assert document["summary"]["caption"] == "a cat"
        assert [item["caption"] for item in document["items"]] == ["a tree", "a rock", "red letters"]

    def test_the_rendered_text_the_keys_and_the_boxes_are_never_read_as_triggers(self, index) -> None:
        # `119` is the pixel offset x2 - 256 and, as a handle, would be an artist of the table.
        numeric = FuzzyEngramIndex(["by 119", *ARTISTS])
        prompt = self._layout("a cat, by wlop", "a tree", text="by wlop")

        cleaned, artists = numeric.tokenize_prompt(prompt)

        assert [a.name for a in artists] == ["by wlop"]
        document = json.loads(cleaned)
        assert document["items"][-1]["text"] == "by wlop"
        assert [item["bbox"] for item in document["items"]] == [item["bbox"] for item in json.loads(prompt)["items"]]
        assert cleaned == prompt.replace('"a cat, by wlop"', '"a cat"')

    def test_a_layout_without_a_match_is_byte_identical(self, index) -> None:
        prompt = self._layout("a cat, in the rain", "a tree", 'Caf\u00e9 "quoted" \\ \n done')

        assert index.tokenize_prompt(prompt) == (prompt, [])

    def test_a_fenced_layout_is_read_in_its_captions_and_the_fence_stays(self, index) -> None:
        layout = self._layout("a cat, by wlop", "a tree")
        prompt = f"\n```json\n{layout}\n```\n"

        cleaned, artists = index.tokenize_prompt(prompt)

        assert [a.name for a in artists] == ["by wlop"]
        assert cleaned == prompt.replace('"a cat, by wlop"', '"a cat"')
        assert json.loads(cleaned.strip().removeprefix("```json").removesuffix("```"))["summary"]["caption"] == "a cat"

    def test_a_fenced_layout_without_a_match_is_byte_identical(self, index) -> None:
        prompt = f"```json\n{self._layout('a cat, in the rain', 'a tree')}\n```"

        assert index.tokenize_prompt(prompt) == (prompt, [])

    def test_a_changed_caption_keeps_every_other_byte_including_escapes_and_whitespace(self, index) -> None:
        prompt = '{ "summary" : {"caption" : "a caf\\u00e9, by wlop" , "x":"by chen bin"},\n"n": 119 }'

        cleaned, artists = index.tokenize_prompt(prompt)

        assert cleaned == '{ "summary" : {"caption" : "a café" , "x":"by chen bin"},\n"n": 119 }'
        assert [a.name for a in artists] == ["by wlop"]

    def test_captions_nested_anywhere_are_read_and_non_string_captions_are_not(self, index) -> None:
        prompt = '{"a":{"b":[{"caption":"by wlop, deep"}]},"caption":["by chen bin"],"c":{"caption":5}}'

        cleaned, artists = index.tokenize_prompt(prompt)

        assert cleaned == '{"a":{"b":[{"caption":"deep"}]},"caption":["by chen bin"],"c":{"caption":5}}'
        assert [a.name for a in artists] == ["by wlop"]

    @pytest.mark.parametrize(
        ("prompt", "expected"),
        [
            ('["by wlop"]', '["by wlop"]'),
            ('"by wlop"', '"by wlop"'),
            ("by wlop, {not json", "{not json"),
        ],
    )
    def test_anything_that_is_not_a_json_object_is_plain_text(self, index, prompt: str, expected: str) -> None:
        assert index.tokenize_prompt(prompt)[0] == expected
