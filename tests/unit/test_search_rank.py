"""The pure parts of retrieval: query building, term weights, collapsing and fusion."""

from __future__ import annotations

import math
import uuid

import pytest

from docai.db.types import Vector, format_vector, parse_vector
from docai.search.retrieve import collapse, edit_distance, fuse, idf, or_query

A, B, C = (uuid.UUID(int=n) for n in (1, 2, 3))


def chunk(n: int) -> uuid.UUID:
    return uuid.UUID(int=1000 + n)


def test_or_query_quotes_every_term() -> None:
    assert or_query(["northwind", "usb-c", "2041"]) == "'northwind' | 'usb-c' | '2041'"


@pytest.mark.parametrize("hostile", ["a' | 'b", "x:*", "!y", "(z)", "a & b", "<->", "'", "-"])
def test_or_query_leaves_no_query_syntax(hostile: str) -> None:
    out = or_query([hostile])
    assert all(ch.isalnum() or ch in "'-" for ch in out)
    assert out.count("'") in (0, 2)


def test_or_query_of_nothing_is_empty() -> None:
    assert or_query([]) == ""
    assert or_query(["!!", "--"]) == ""


def test_idf_rewards_rare_terms() -> None:
    rare, common, everywhere = idf(1000, 1), idf(1000, 300), idf(1000, 1000)
    assert rare > common > everywhere > 0
    assert rare == pytest.approx(math.log(1 + 999.5 / 1.5))
    assert idf(10, 0) > idf(10, 1)  # a term found nowhere never divides by zero


def test_collapse_keeps_each_documents_best_chunk() -> None:
    rows = [(chunk(1), A, 0.9), (chunk(2), B, 0.8), (chunk(3), A, 0.7), (chunk(4), C, 0.1)]
    assert collapse(rows) == [(chunk(1), A, 0.9), (chunk(2), B, 0.8), (chunk(4), C, 0.1)]


def test_fusion_sums_reciprocal_ranks() -> None:
    hits = fuse(
        {
            "lexical": [(chunk(1), A, 3.0), (chunk(2), B, 2.0)],
            "semantic": [(chunk(3), B, 0.71), (chunk(4), C, 0.65), (chunk(5), A, 0.2)],
        },
        k=60,
    )
    assert [h.job_id for h in hits] == [B, A, C]
    b, a, c = hits
    assert b.score == pytest.approx(1 / 62 + 1 / 61)
    assert a.score == pytest.approx(1 / 61 + 1 / 63)
    assert c.score == pytest.approx(1 / 62)
    assert b.ranks == {"lexical": 2, "semantic": 1}
    assert (b.similarity, a.similarity, c.similarity) == (0.71, 0.2, 0.65)
    # The passage shown is the one that matched the user's words, when there is one.
    assert (b.chunk_id, a.chunk_id, c.chunk_id) == (chunk(2), chunk(1), chunk(4))


def test_fusion_prefers_agreement_over_one_top_rank() -> None:
    hits = fuse(
        {
            "lexical": [(chunk(1), A, 1.0), (chunk(2), B, 1.0)],
            "semantic": [(chunk(3), C, 1.0), (chunk(4), B, 1.0)],
        }
    )
    assert hits[0].job_id == B


def test_equal_scores_go_to_the_document_with_word_evidence() -> None:
    # A is the nearest neighbour, B the only document containing the words: both rank first
    # in one list. Whatever their ids, B comes first.
    for first, second in ((A, B), (B, A)):
        lists = {"semantic": [(chunk(1), first, 0.6)], "lexical": [(chunk(2), second, 1.0)]}
        assert [h.job_id for h in fuse(lists)] == [second, first]
        assert [h.job_id for h in fuse(dict(reversed(list(lists.items()))))] == [second, first]


def test_complete_matches_come_first_whatever_their_fused_score() -> None:
    lists = {
        "lexical": [(chunk(1), A, 3.0), (chunk(2), B, 2.0), (chunk(3), C, 1.0)],
        "semantic": [(chunk(4), A, 0.9), (chunk(5), B, 0.8)],
    }
    assert [h.job_id for h in fuse(lists)] == [A, B, C]
    # C is in one list only, at its end, but it alone contains every word asked for.
    hits = fuse(lists, complete={C})
    assert [h.job_id for h in hits] == [C, A, B]
    assert hits[0].score < hits[1].score  # scores are reported as they were
    # Among complete matches the fused order holds; a set naming no result changes nothing.
    assert [h.job_id for h in fuse(lists, complete={C, B})] == [B, C, A]
    assert [h.job_id for h in fuse(lists, complete={uuid.UUID(int=99)})] == [A, B, C]


def test_fusion_order_is_stable_for_ties() -> None:
    lists = {"lexical": [(chunk(1), B, 1.0)], "filter": [(chunk(2), A, 1.0)]}
    assert [h.job_id for h in fuse(lists)] == [A, B]
    assert [h.job_id for h in fuse(dict(reversed(list(lists.items()))))] == [A, B]


def test_edit_distance() -> None:
    assert edit_distance("dunmore", "dunmore") == 0
    assert edit_distance("dunmroe", "dunmore") == 1  # neighbours swapped
    assert edit_distance("nortwind", "northwind") == 1  # letter dropped
    assert edit_distance("northwindd", "northwind") == 1  # letter added
    assert edit_distance("northwand", "northwind") == 1  # letter replaced
    assert edit_distance("cedar", "radec") == 4
    assert edit_distance("", "abc") == 3
    assert edit_distance("ca", "abc") == 3  # one swap, then no further edit of that pair


def test_vector_text_form_round_trips() -> None:
    values = [0.1, -2.5, 1e-9, 3.0]
    assert format_vector(values) == "[0.1,-2.5,1e-09,3.0]"
    assert parse_vector(format_vector(values)) == values
    assert parse_vector("[]") == []
    assert Vector(384).get_col_spec() == "vector(384)"
