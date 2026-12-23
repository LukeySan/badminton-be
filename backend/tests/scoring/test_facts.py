"""Match facts in the decoder (decoder.Facts): the number of games and the final
scores the user remembers, as near-certain constraints (FACT_EPS), and fits_facts to
tell when the decoder had to break one."""

import dataclasses
from typing import Any

from app.models import Team
from app.scoring.decoder import (
    UNFINISHED,
    DecoderRally,
    Facts,
    Start,
    end_fits,
    fits_facts,
    game_end_fits,
    path_games,
    posteriors_full,
    viterbi,
)
from app.scoring.inputs import SWITCH_PRIOR
from app.scoring.score import Computed, MatchIn, compute
from tests.scoring import benchmark
from tests.scoring.builder import build
from tests.scoring.test_rules import game, serves

NO_EVIDENCE: list[DecoderRally] = [{"counts": True} for _ in range(36)]
START = Start(first_server="near")


def test_without_evidence_the_final_score_decides() -> None:
    """36 points nobody saw: the final score 21-15 and "one game" leave one way to
    count them (21 for A, 15 for B, the game ending on the last)."""
    facts = Facts(games=1, finals={1: (21, 15)})
    path = viterbi(NO_EVIDENCE, START, switch_prior=SWITCH_PRIOR, facts=facts)
    assert path_games(path) == [(1, 21, 15, True)]
    assert fits_facts(path, facts)
    post = posteriors_full(NO_EVIDENCE, START, switch_prior=SWITCH_PRIOR, facts=facts)
    # The last point must be A's (it ends the game at 21-15)
    assert post.rallies[-1]["near"] > 0.99


def test_a_game_that_didnt_finish_stays_open() -> None:
    """The serves say A won 21-15; the user says the game didn't finish. A path that
    keeps it open costs a few mismatched serves, far less than breaking the fact, so
    the decoder takes it."""
    rallies = serves(game("A", 15))
    facts = Facts(games=1, finals={1: UNFINISHED})
    path = viterbi(
        rallies, START, serve_eps=0.05, switch_prior=SWITCH_PRIOR, facts=facts
    )
    assert fits_facts(path, facts)
    assert [g[3] for g in path_games(path)] == [False]
    loose = viterbi(rallies, START, serve_eps=0.05, switch_prior=SWITCH_PRIOR)
    assert path_games(loose)[0] == (1, 21, 15, True)


def test_facts_that_fit_change_nothing() -> None:
    rallies = serves(game("A", 15) + ["B", "A"])
    facts = Facts(games=2, finals={1: (21, 15), 2: UNFINISHED})
    with_facts = viterbi(rallies, START, serve_eps=0.05, switch_prior=SWITCH_PRIOR,
                         facts=facts)  # fmt: skip
    without = viterbi(rallies, START, serve_eps=0.05, switch_prior=SWITCH_PRIOR)
    assert [d.winner for d in with_facts] == [d.winner for d in without]
    assert fits_facts(with_facts, facts)


def test_a_wrong_final_score_is_broken_only_without_a_fitting_path() -> None:
    """The serves are clear: 21-15 in 36 points. "21-18" needs 39 points: no path fits
    (missed points aren't possible here), so the decoder breaks the fact."""
    rallies = serves(game("A", 15))
    facts = Facts(finals={1: (21, 18)})
    path = viterbi(
        rallies, START, serve_eps=0.05, switch_prior=SWITCH_PRIOR, facts=facts
    )
    assert not fits_facts(path, facts)


def test_fact_checks() -> None:
    f = Facts(games=2, finals={1: (21, 15)})
    assert game_end_fits(f, (0, 0, 20, 15, "A", 0), "A")  # 21-15: as remembered
    assert not game_end_fits(f, (0, 0, 20, 16, "A", 0), "A")  # 21-16
    assert game_end_fits(f, (0, 0, 5, 5, "A", 0), "B")  # not a game end
    assert game_end_fits(f, (1, 0, 20, 3, "A", 1), "A")  # game 2 ends 2-0: the match
    # 1-1 after the video's second game: fine, the 3rd isn't in the video
    assert game_end_fits(f, (1, 0, 3, 20, "B", 1), "B")
    assert not game_end_fits(Facts(games=1), (1, 0, 3, 20, "B", 1), "B")  # game 2
    one = Facts(games=1)
    assert game_end_fits(one, (0, 0, 20, 3, "A", 0), "A")  # a one-game video may finish
    three = Facts(games=3)
    assert not game_end_fits(three, (1, 0, 20, 3, "A", 1), "A")  # over before game 3
    # Ends: games played, and a remembered final score for a game still on
    assert end_fits(one, (0, 0, 7, 3, "A", 0))
    assert end_fits(one, (1, 0, 0, 0, "A", 1))  # game 1 just ended: one game played
    assert not end_fits(one, (1, 0, 2, 0, "A", 1))  # game 2 under way
    assert not end_fits(Facts(finals={1: (21, 15)}), (0, 0, 20, 15, "A", 0))
    assert end_fits(Facts(finals={1: UNFINISHED}), (0, 0, 20, 15, "A", 0))
    assert end_fits(f, None) and end_fits(None, (0, 0, 1, 1, "A", 0))
    assert not Facts() and Facts(games=1)


# --- in the app (score.compute): the switch setting, facts, their questions -------

TEAM: dict[Any, Team] = {"A": "near", "B": "far"}
# 21-12 to the near team, 9-21, 21-14: the third game passes 11
THREE_GAMES: list[Team | None] = [
    TEAM[w] for w in game("A", 12) + game("B", 9) + game("A", 14)
]
ALL: tuple[Any, ...] = ("after_game_1", "after_game_2", "game_3_at_11")


def three_games(stays: tuple[Any, ...], **kwargs: Any) -> MatchIn:
    rallies, evidence = build(THREE_GAMES, stays=stays)
    return MatchIn(rallies=rallies, start_id=1, end_id=len(rallies), evidence=evidence,
                   **kwargs)  # fmt: skip


def switch_questions(c: Computed) -> dict[str | None, str]:
    return {q.change: q.reason for q in c.questions if q.kind == "switched_ends"}


def test_the_setting_decides_every_end_change() -> None:
    """ "Yes, we switch": every change is a switch, decided by the setting, and the
    serves agree, so nothing is asked about ends."""
    c = compute(three_games((), switch_setting="yes"))
    assert [(e.change, e.switched, e.decided_by) for e in c.end_changes] == [
        (ch, True, "setting") for ch in ALL
    ]
    assert switch_questions(c) == {}
    unsure = compute(three_games(()))  # the decoder alone asks about two of them
    assert set(switch_questions(unsure)) == {"after_game_2", "game_3_at_11"}


def test_a_setting_the_serves_contradict_is_confirmed() -> None:
    """They never switched, but the user said they do: after game 1 the serves say
    otherwise (P >= 0.95), so the quick check asks about that change; answering it
    overrides the setting for that change only."""
    m = three_games(ALL, switch_setting="yes")
    c = compute(m)
    assert switch_questions(c) == {
        "after_game_1": "You said you switch ends, but the serves say you stayed after game 1"
    }
    q = next(q for q in c.questions if q.kind == "switched_ends")
    assert q.probability is not None and q.probability <= 0.05  # P(switched)
    answered = compute(dataclasses.replace(m, switched_ends={"after_game_1": False}))
    assert switch_questions(answered) == {}
    assert [(e.change, e.decided_by) for e in answered.end_changes][0] == (
        "after_game_1",
        "user",
    )
    assert all(e.decided_by == "setting" for e in answered.end_changes[1:])
    # "No" when they did switch after game 1
    c = compute(three_games((), switch_setting="no"))
    assert switch_questions(c) == {
        "after_game_1": "You said you don't switch ends, but the serves say you did after game 1"
    }


def test_facts_that_fit_are_used_and_others_ignored_with_a_question() -> None:
    m = three_games(())
    good = Facts(games=3, finals={1: (21, 12), 2: (9, 21)})
    c = compute(dataclasses.replace(m, facts=good))
    assert c.facts == "used"
    assert [(g.near, g.far) for g in c.games][:2] == [(21, 12), (9, 21)]
    assert "final_scores" not in {q.kind for q in c.questions}
    bad = Facts(games=1, finals={1: (21, 3)})
    c = compute(dataclasses.replace(m, facts=bad))
    assert c.facts == "ignored"
    assert c.questions[0].kind == "final_scores"  # about the whole match: first
    assert (
        c.questions[0].reason
        == "The score doesn't add up with the final scores you entered"
    )
    assert [(g.near, g.far) for g in c.games][:2] == [(21, 12), (9, 21)]  # as without


def test_true_final_scores_on_the_benchmark_matches() -> None:
    """The 4 labeled matches with their true games as facts (tests/scoring/
    benchmark.py): 35 quick-check questions without, 32 with. match 5 (two finished
    games) gains the most: 21 -> 17 (3 "real rally?" and its end-change question
    fewer) and both games exact without a single answer; match 3 asks one "real
    rally?" more; match 1 and 4 end mid-game, so there's no score to pin."""
    counts = {}
    for name in benchmark.TRUE_FINALS:
        without, with_facts = benchmark.run(name), benchmark.run(name, facts=True)
        assert with_facts.facts == "used"
        counts[name] = (len(without.questions), len(with_facts.questions))
    assert counts == {
        "match1": (1, 1),
        "match3": (7, 8),
        "match4": (6, 6),
        "match5": (21, 17),
    }
    assert sum(a for a, _ in counts.values()) - sum(b for _, b in counts.values()) == 3
    match5 = benchmark.run("match5", facts=True)
    assert [(g.near, g.far, g.finished) for g in match5.games] == [
        (21, 17, True),
        (21, 13, True),
    ]
    assert [(g.near, g.far) for g in benchmark.run("match5").games] == [
        (21, 18),
        (19, 14),
    ]
