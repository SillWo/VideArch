from video_transcribe.diarization import process
import pytest


def test_three_speakers_and_overlap_preserve_words_and_turn_order():
    words = [
        {"text": t, "start": a, "end": b}
        for t, a, b in [
            ("A", 0, 0.5),
            ("short", 0.6, 0.8),
            ("B", 0.9, 1.4),
            ("again", 1.5, 2),
        ]
    ]
    out = process(
        [{"text": "A short B again", "words": words}],
        [
            {"start": 0, "end": 0.5, "speaker": "x"},
            {"start": 0.6, "end": 0.8, "speaker": "x"},
            {"start": 0.9, "end": 1.4, "speaker": 7},
            {"start": 1.3, "end": 2, "speaker": "x"},
            {"start": 1.3, "end": 1.8, "speaker": "third"},
        ],
    )
    assert [s["speaker"] for s in out["segments"]] == [
        "speaker_1",
        "speaker_2",
        "speaker_1",
    ]
    assert len(out["decisions"]) == 4
    assert out["diagnostics"]["speaker_count"] == 3
    assert out["decisions"][2]["overlap"] is True


def test_nine_plus_labels_and_missing_word_times_are_kept():
    labels = list(range(11))
    out = process(
        [
            {
                "id": "s",
                "words": [{"text": "unknown"}, {"text": "known", "start": 0, "end": 1}],
            }
        ],
        [{"start": 0, "end": 1, "speaker": i} for i in labels],
    )
    assert len(out["decisions"]) == 2
    assert out["segments"][0]["words"][0]["text"] == "unknown"
    assert out["segments"][0]["words"][0]["start"] is None
    assert out["diagnostics"]["speaker_count"] == 11


def test_parts_shift_times_and_split_turns():
    out = process(
        [
            {"part_id": "p1", "words": [{"text": "one", "start": 0, "end": 1}]},
            {"part_id": "p2", "words": [{"text": "two", "start": 0, "end": 1}]},
        ],
        [
            {"start": 0, "end": 1, "speaker": "v"},
            {"start": 3, "end": 4, "speaker": "v"},
        ],
        parts=[
            {"part_id": "p1", "offset_seconds": 0, "duration_seconds": 1},
            {"part_id": "p2", "offset_seconds": 3, "duration_seconds": 1},
        ],
    )
    assert len(out["segments"]) == 2
    assert [x["start"] for x in out["segments"]] == [0, 3]
    assert [x["part_id"] for x in out["segments"]] == ["p1", "p2"]


def test_plain_words_survive_and_keep_stable_ids():
    text = "Нет таймкодов отдельных слов"
    out = process([{"text": text, "start": 0, "end": 1}], [])
    assert out["segments"][0]["words"][0]["word_id"] == "segment-1:word-1"
    assert out["segments"][0]["text"] == text


def _meeting(tokens, tracks, **options):
    words = [dict(text=t, start=a, end=b) for t, a, b in tokens]
    return process(
        [dict(id="s", words=words, text="".join(w["text"] for w in words))],
        [dict(start=a, end=b, speaker=s) for a, b, s in tracks],
        **options,
    )


def test_equal_coverage_does_not_inherit_the_first_candidate():
    result = _meeting(
        [("Я", 0, 1), (" да", 1, 2), (" мы", 2, 3)], [(0, 2, "A"), (1, 3, "B")]
    )
    middle = result["decisions"][1]
    assert middle["speaker"] is None and middle["reason"] == "ambiguous"
    assert middle["candidates"] == ["speaker_1", "speaker_2"] and middle["overlap"]


def test_sequential_voices_keep_both_candidates_and_support_the_edge():
    result = _meeting(
        [("любом", 0, 1), (" случае.", 1, 2.04)], [(0, 1.399, "A"), (1.911, 2.2, "B")]
    )
    word = result["decisions"][1]
    assert word["speaker"] == "speaker_1" and word["reason"] == "supported_edge"
    assert (
        not word["overlap"]
        and len(word["scores"]) == 2
        and len(word["candidates"]) == 2
    )


def test_partial_edge_and_no_one_sided_fill_of_goodbye():
    result = _meeting(
        [("Всем", 0, 1), (" пока.", 1, 2.04), (" Пока!", 2.04, 2.4)], [(0, 1.274, "x")]
    )
    assert [(t["speaker"], t["text"]) for t in result["segments"]] == [
        ("speaker_1", "Всем пока."),
        (None, "Пока!"),
    ]


def test_real_gap_is_bounded_and_stays_within_part():
    words = [("Я", 0, 0.5), (" сегодня", 0.5, 0.9), (" посмотрю", 0.9, 1.5)]
    tracks = [(0, 0.5, 1), (0.9, 1.5, 1)]
    assert _meeting(words, tracks)["decisions"][1]["reason"] == "bridged_internal_gap"
    parts = [
        dict(part_id="a", offset_seconds=0, duration_seconds=0.9),
        dict(part_id="b", offset_seconds=0.9, duration_seconds=0.6),
    ]
    assert _meeting(words, tracks, parts=parts)["decisions"][1]["speaker"] is None
    assert (
        _meeting(words, tracks, policy={"bridge_max_duration": 0.25})["decisions"][1][
            "speaker"
        ]
        is None
    )


def test_continuation_does_not_merge_interjection():
    turns = _meeting(
        [("Давайте", 0, 1), (" да", 1, 2), (" завтра", 2, 3)],
        [(0, 1, 1), (1, 2, 2), (2, 3, 1)],
    )["segments"]
    assert len(turns) == 3
    assert turns[2]["relations"] == [
        dict(
            type="possible_continuation", target_id=turns[0]["id"], status="hypothesis"
        )
    ]


def test_unknown_duration_subtokens_and_segment_fallback():
    result = _meeting([("при", 0, 1), ("вет", 1, 2), (" всем", 2, 3)], [])
    assert result["segments"][0]["text"] == "привет всем"
    assert result["diagnostics"]["max_uncovered_speech_seconds"] == 3
    tracks = [dict(start=0, end=0.8, speaker=1), dict(start=0.8, end=1, speaker=2)]
    assert (
        process([dict(text="сегмент", start=0, end=1)], tracks)["segments"][0][
            "speaker"
        ]
        is None
    )
    assert (
        process([dict(text="сегмент", start=0, end=0.8)], tracks)["segments"][0][
            "speaker"
        ]
        == "speaker_1"
    )


def test_invalid_times_preserve_text_and_have_no_invented_times():
    result = _meeting(
        [("раз", 0, 0.5), (" два", 0.6, 0.6), (" три", float("nan"), 1)], [(0, 1, 1)]
    )
    assert result["segments"][-1]["text"] == "два три"
    assert result["segments"][-1]["start"] is None
    assert all(
        w["start"] is None and w["end"] is None for w in result["segments"][-1]["words"]
    )


def test_channel_order_and_duplicate_intervals_do_not_distort_coverage():
    tracks = [(0, 0.6, "xx"), (0.1, 0.6, "xx"), (0.4, 1, "other")]
    a = _meeting([("да", 0, 1)], tracks)
    b = _meeting([("да", 0, 1)], reversed(tracks))
    assert a == b
    assert a["decisions"][0]["overlap_pairs"][0]["duration"] == pytest.approx(0.2)
    assert a["decisions"][0]["activity_order"] == ["speaker_1", "speaker_2"]
    assert a["decisions"][0]["scores"]["speaker_1"]["duration"] == pytest.approx(0.6)
    assert a["decisions"][0]["speaker"] is None


def test_policy_validation_and_cancellation():
    with pytest.raises(ValueError):
        process([], [], policy={"min_coverage": 5})
    with pytest.raises(InterruptedError):
        process([], [], cancelled=lambda: True)


def test_invalid_intervals_and_unknown_parts_are_rejected():
    with pytest.raises(ValueError):
        process([], [{"start": 1, "end": 1, "speaker": "v"}])
    with pytest.raises(ValueError):
        process([{"part_id": "missing", "words": []}], [])


def test_no_activity_is_unresolved_and_ties_are_ambiguous():
    unknown = process([{"words": [{"text": "x", "start": 2, "end": 3}]}], [])
    assert unknown["segments"][0]["attribution"]["reason"] == "no_activity"
    tied = process(
        [{"words": [{"text": "x", "start": 0, "end": 1}]}],
        [
            {"start": 0, "end": 0.5, "speaker": "a"},
            {"start": 0, "end": 0.5, "speaker": "b"},
        ],
    )
    assert tied["segments"][0]["attribution"]["reason"] == "ambiguous"


def test_short_near_full_coverage_does_not_require_minimum_duration():
    out = process(
        [{"words": [{"text": "yes", "start": 0, "end": 0.08}]}],
        [{"start": 0, "end": 0.08, "speaker": "v"}],
    )
    assert out["segments"][0]["speaker"] == "speaker_1"


def test_decisions_include_candidate_coverage_and_no_fake_time():
    out = process(
        [{"words": [{"text": "x", "start": 0, "end": 0.5}]}],
        [
            {"start": 0, "end": 0.3, "speaker": "a"},
            {"start": 0.2, "end": 0.5, "speaker": "b"},
        ],
    )
    d = out["decisions"][0]
    assert set(d["scores"]) == {"speaker_1", "speaker_2"}
    assert all("duration" in s and "fraction" in s for s in d["scores"].values())
    assert d["margin"] >= 0


def test_reconstructed_text_has_no_duplicate_spaces():
    out = process(
        [{"words": [{"text": "hello "}, {"text": " world"}, {"text": "!"}]}], []
    )
    assert out["segments"][0]["text"] == "hello world !"
