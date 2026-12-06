"""Voting keeps the notes enough sampled answers agree on, one vote per answer, at the voters' median timing."""

from mtx import fmt
from mtx.evaluate.vote import add_agreed_notes, vote_notes

N = fmt.Note


def test_a_note_needs_its_votes_from_different_answers_with_onsets_close_together():
    answers = [
        [N(10, 60, 20), N(30, 62, 40)],
        [N(11, 60, 22), N(50, 64, 55)],
        # The second C4 is this answer's own: it cannot vote twice for the first, and starts a note of its own.
        [N(12, 60, 18), N(13, 60, 30)],
    ]
    assert vote_notes(answers, 3) == [N(11, 60, 20)]
    assert vote_notes(answers, 2) == [N(11, 60, 20)]
    assert vote_notes(answers, 1) == [N(11, 60, 20), N(13, 60, 30), N(30, 62, 40), N(50, 64, 55)]


def test_onsets_three_frames_apart_are_two_notes():
    assert vote_notes([[N(10, 60, 20)], [N(13, 60, 20)]], 2) == []
    assert vote_notes([[N(10, 60, 20)], [N(12, 60, 21)]], 2) == [N(10, 60, 20)]


def test_agreed_notes_join_the_greedy_answer_only_where_it_has_no_note():
    greedy = [N(10, 60, 20)]
    answers = [[N(11, 60, 25), N(30, 62, 40)], [N(11, 60, 25), N(31, 62, 38)], [N(50, 64, 55)]]
    # The agreed C4 at frame 11 is the greedy one, which keeps its own timing; the agreed D4 is new.
    assert add_agreed_notes(greedy, answers, 2) == [N(10, 60, 20), N(30, 62, 38)]
    assert add_agreed_notes(greedy, answers, 3) == greedy
