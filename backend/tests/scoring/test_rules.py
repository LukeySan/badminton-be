"""Badminton's scoring rules in the decoder (app/scoring/decoder.py): games to 21, win
by 2, 30 caps it, best of 3, the rally winner serves, the game winner serves first in
the next game, service courts; and the decoder works in TEAMS: evidence by side goes
through where each team stands now, and whether the players changed ends (after each
game, at 11 in game 3) is decided from the serves, not assumed."""

from app.scoring.decoder import (
    DecoderRally,
    EndChange,
    Match,
    Outcome,
    Start,
    State,
    Team,
    advance,
    end_change,
    game_winner,
    path_end_changes,
    path_games,
    posteriors,
    posteriors_full,
    replay,
    step,
    viterbi,
)
from app.scoring.inputs import END_CHANGE_SURE, SWITCH_PRIOR

ALL_CHANGES: tuple[EndChange, ...] = ("after_game_1", "after_game_2", "game_3_at_11")

M = Match(Start())


def play(*runs: tuple[str, int]) -> list[Outcome]:
    out: list[Outcome] = []
    for team, n in runs:
        out += [team] * n  # type: ignore[list-item]
    return out


def game(winner: Team, loser_points: int) -> list[Outcome]:
    """A game the winner takes 21-loser_points, the points alternating at first."""
    loser: Team = "B" if winner == "A" else "A"
    return [winner, loser] * loser_points + [winner] * (21 - loser_points)


def test_game_to_21_win_by_2_and_30_caps_it() -> None:
    assert game_winner(21, 19) == "A"
    assert game_winner(21, 20) is None  # deuce: win by 2
    assert game_winner(22, 20) == "A"
    assert game_winner(28, 29) is None
    assert game_winner(29, 29) is None
    assert game_winner(30, 29) == "A"  # 30 caps it
    assert game_winner(29, 30) == "B"
    assert game_winner(15, 21) == "B"


def test_deuce_continues_until_two_clear() -> None:
    states = replay(play(("A", 20), ("B", 20), ("A", 1), ("B", 1), ("A", 2)))
    assert states[40] == (0, 0, 20, 20, "B", 0)
    assert states[42] == (0, 0, 21, 21, "B", 0)  # 21-21: still the same game
    assert states[-1] == (1, 0, 0, 0, "A", 1)  # 23-21; ends changed


def test_29_all_next_point_wins() -> None:
    state = replay(play(("A", 20), ("B", 20)) + play(*[("A", 1), ("B", 1)] * 9))[-1]
    assert state is not None and state[2:4] == (29, 29)
    assert step(state, "B") == (0, 1, 0, 0, "B", 0)  # 29-30: B wins, serves next game


def test_game_change_resets_the_score_and_the_winner_serves() -> None:
    states = replay(play(("B", 5), ("A", 21)))
    assert states[-1] == (1, 0, 0, 0, "A", 1)
    assert M.side_of_a(states[-1]) == "far"  # ends changed after game 1
    # The score alone doesn't move anyone: step() keeps the ends
    assert step(states[-2], "A") == (1, 0, 0, 0, "A", 0)


def test_end_change_points() -> None:
    """After game 1, after game 2, and in game 3 when the leading score first reaches
    11 (either team); nowhere else, and not when the match ends."""
    s: State = (0, 0, 20, 3, "A", 0)
    assert end_change(s, step(s, "A")) == "after_game_1"
    s = (1, 0, 3, 20, "B", 1)
    assert end_change(s, step(s, "B")) == "after_game_2"
    s = (1, 1, 10, 3, "A", 0)
    assert end_change(s, step(s, "A")) == "game_3_at_11"
    s = (1, 1, 3, 10, "B", 0)
    assert end_change(s, step(s, "B")) == "game_3_at_11"
    s = (1, 1, 11, 10, "B", 1)
    assert end_change(s, step(s, "B")) is None  # 11 reached already
    s = (1, 1, 10, 3, "B", 0)
    assert end_change(s, step(s, "B")) is None
    s = (1, 1, 20, 3, "A", 1)
    assert step(s, "A") is None and end_change(s, None) is None  # match over
    assert step(None, "A") is None
    s = (1, 0, 5, 5, "A", 1)
    assert end_change(s, step(s, "A")) is None


def test_best_of_three_and_ends_in_game_three() -> None:
    s = replay(play(("A", 21), ("B", 21)))[-1]
    assert s == (1, 1, 0, 0, "B", 0) and s is not None
    assert M.side_of_a(s) == "near"  # changed twice
    after = advance((1, 1, 10, 3, "A", 0), "A")
    assert after == (1, 1, 11, 3, "A", 1)
    assert after is not None and M.side_of_a(after) == "far"  # 11 in game 3
    stayed = advance((1, 1, 10, 3, "A", 0), "A", switch=False)
    assert stayed is not None and M.side_of_a(stayed) == "near"


def test_service_courts_as_seen_from_the_camera() -> None:
    assert M.serve((0, 0, 0, 0, "A", 0)) == ("near", "R")  # even: right court
    assert M.serve((0, 0, 1, 0, "A", 0)) == ("near", "L")
    assert M.serve((0, 0, 0, 0, "B", 0)) == ("far", "L")  # far server faces the camera
    assert M.serve((0, 0, 0, 3, "B", 0)) == ("far", "R")
    # Team A after changing ends: it serves from the far side
    assert M.serve((1, 0, 0, 0, "A", 1)) == ("far", "L")
    assert M.serve((1, 0, 1, 0, "A", 1)) == ("far", "R")


def serves(
    winners: list[Outcome], stays: tuple[EndChange, ...] = ()
) -> list[DecoderRally]:
    """What a perfect serve read gives for these winners (the worker's trust levels:
    side 0.98, far-serve court 0.9), the players changing ends by the rules except at
    the points in `stays`; plus the serve after the last point."""
    rallies: list[DecoderRally] = []
    state: State | None = Start().state(winners[0] or "A")
    for w in [*winners, None]:
        if state is not None:
            side, court = M.serve(state)
            p_near = 0.98 if side == "near" else 0.02
            far_r = 0.9 if court == "R" else 0.1
            rallies.append({"serve": {
                ("near", "R"): p_near / 2, ("near", "L"): p_near / 2,
                ("far", "R"): (1 - p_near) * far_r,
                ("far", "L"): (1 - p_near) * (1 - far_r),
            }})  # fmt: skip
        else:
            rallies.append({})
        change = end_change(state, step(state, w))
        state = advance(state, w, switch=change not in stays)
    return rallies


def test_two_games_the_near_team_of_game_1_plays_game_2_from_the_far_side() -> None:
    """Team A (near at the start) wins game 1 21-15; in game 2 it stands far, so a
    serve from the FAR side is A serving. The decoder names the winners by team."""
    winners = game("A", 15) + game("B", 18)[:-3]  # game 2 still on
    rallies = serves(winners)
    path = viterbi(rallies, serve_eps=0.05, switch_prior=SWITCH_PRIOR)
    assert [d.winner for d in path[: len(winners)]] == winners
    first_of_game_2 = 36
    assert path[first_of_game_2].state == (1, 0, 0, 0, "A", 1)
    assert path[first_of_game_2].serve == ("far", "L")  # A serves, from the far side
    a_wins = [d for d in path[first_of_game_2:-1] if d.winner == "A"]
    assert a_wins and {d.side for d in a_wins} == {"far"}
    assert path_games(path[: len(winners)])[0] == (1, 21, 15, True)
    # Reached by game 1's last point; rally 37 (index 36) is the first on new ends
    assert path_end_changes(path) == [("after_game_1", 36, True)]
    post = posteriors_full(rallies, serve_eps=0.05, switch_prior=SWITCH_PRIOR)
    assert post.switched["after_game_1"] > 0.8  # leans to switched; not sure: asked
    assert post.reached["after_game_1"] > 0.99


def test_the_landing_counts_for_the_team_on_that_side_now() -> None:
    """Landing guesses only (no serves): "the near side won" is team A in game 1 and
    team B in game 2, after they changed ends."""
    winners = game("A", 0) + ["B", "B", "A"]
    near_won = [w == "A" for w in winners[:21]] + [w == "B" for w in winners[21:]]
    rallies: list[DecoderRally] = [
        {"q_near": 0.99 if near else 0.01, "counts": True} for near in near_won
    ]
    path = viterbi(rallies, Start(first_server="near"))
    assert [d.winner for d in path] == winners
    assert [d.side for d in path[21:]] == ["near", "near", "far"]


def test_three_games_with_the_switch_at_11_in_game_3() -> None:
    winners = game("A", 12) + game("B", 9) + game("A", 14)
    rallies = serves(winners)
    path = viterbi(rallies, serve_eps=0.05, switch_prior=SWITCH_PRIOR)
    # Every winner right but the match's last point's (no serve after it)
    assert [d.winner for d in path[: len(winners) - 1]] == winners[:-1]
    assert [g[:3] for g in path_games(path[: len(winners) - 1])] == [
        (1, 21, 12), (2, 9, 21), (3, 20, 14),
    ]  # fmt: skip
    changes = path_end_changes(path)
    assert [(c, s) for c, _, s in changes] == [
        ("after_game_1", True), ("after_game_2", True), ("game_3_at_11", True),
    ]  # fmt: skip
    # Game 3 alternates A, B from the start: A's 11th point makes it 11-10
    first_after = changes[2][1]
    before = path[first_after - 1].state
    assert before is not None and before[2:4] == (10, 10)
    after = path[first_after].state
    assert after is not None and after[2:4] == (11, 10)
    assert M.side_of_a(before) == "near"  # A near in game 3 (changed twice)...
    assert M.side_of_a(after) == "far"  # ...and far from 11 on
    # Game 1's change is certain; the later ones lean the right way but the serves
    # can't settle them (see test_unsure_changes_are_settled_by_asking)
    post = posteriors_full(rallies, serve_eps=0.05, switch_prior=SWITCH_PRIOR)
    assert post.switched["after_game_1"] > 0.99
    assert all(post.switched[c] > 0.5 for c in ALL_CHANGES)


def ask_until_sure(
    rallies: list[DecoderRally], truth: tuple[EndChange, ...]
) -> tuple[list[EndChange], dict[str, bool]]:
    """The quick check's loop: ask about the first end change the decoder isn't sure
    of (END_CHANGE_SURE), answer truthfully (the players stayed at those in `truth`),
    decode again; until it's sure of all."""
    answers: dict[str, bool] = {}
    asked: list[EndChange] = []
    for _ in ALL_CHANGES:
        post = posteriors_full(rallies, serve_eps=0.05, switch_prior=SWITCH_PRIOR,
                               switches=answers)  # fmt: skip
        unsure = [c for c in ALL_CHANGES if c not in answers and c in post.switched
                  and max(post.switched[c], 1 - post.switched[c]) < END_CHANGE_SURE]  # fmt: skip
        if not unsure:
            break
        answers[unsure[0]] = unsure[0] not in truth
        asked.append(unsure[0])
    return asked, answers


def test_players_who_dont_change_ends() -> None:
    """A casual game: nobody moves after the games or at 11. Assuming the rules
    (prior 1, research) gets the later games wrong. The serves alone can't always tell
    "stayed" from "the other team serving" (only the first serve after a game change,
    by the game's winner, separates them), so the unsure changes are asked; with the
    answers every winner is right."""
    winners = game("A", 15) + game("B", 10) + game("A", 8)[:20]  # game 3: 12-8
    rallies = serves(winners, ALL_CHANGES)
    always = viterbi(rallies, serve_eps=0.05, switch_prior=1.0)
    assert [d.winner for d in always[: len(winners)]] != winners
    asked, answers = ask_until_sure(rallies, ALL_CHANGES)
    assert asked and len(asked) <= 3
    path = viterbi(rallies, serve_eps=0.05, switch_prior=SWITCH_PRIOR, switches=answers)
    assert [d.winner for d in path[: len(winners)]] == winners
    assert [(c, s) for c, _, s in path_end_changes(path)] == [
        (c, False) for c in ALL_CHANGES
    ]


def test_unsure_changes_are_settled_by_asking() -> None:
    """Rules followed, or not after game 2 only: asking about the unsure changes
    leaves no wrong winner (the last point aside: no serve after it)."""
    winners = game("A", 12) + game("B", 9) + game("A", 14)
    for truth in [(), ("after_game_2",)]:
        rallies = serves(winners, truth)
        asked, answers = ask_until_sure(rallies, truth)
        assert "after_game_1" not in asked  # that one the serves settle
        path = viterbi(rallies, serve_eps=0.05, switch_prior=SWITCH_PRIOR,
                       switches=answers)  # fmt: skip
        assert [d.winner for d in path[: len(winners) - 1]] == winners[:-1]
        assert [(c, s) for c, _, s in path_end_changes(path)] == [
            (c, c not in truth) for c in ALL_CHANGES
        ]


def test_answers_clamp_the_end_changes() -> None:
    winners = game("A", 15) + ["B", "A", "A"]
    rallies = serves(winners)
    post = posteriors_full(
        rallies, serve_eps=0.05, switch_prior=SWITCH_PRIOR,
        switches={"after_game_1": False},
    )  # fmt: skip
    assert post.switched["after_game_1"] == 0.0
    path = viterbi(rallies, serve_eps=0.05, switch_prior=SWITCH_PRIOR,
                   switches={"after_game_1": False})  # fmt: skip
    assert [(c, s) for c, _, s in path_end_changes(path)] == [("after_game_1", False)]


def test_without_serves_after_it_a_change_is_unsure() -> None:
    """Nothing after game 1 shows the sides: the prior is all there is."""
    winners = game("A", 15) + ["B", "A"]
    rallies = serves(winners)
    for r in rallies[36:]:
        r.pop("serve", None)
    post = posteriors_full(rallies, serve_eps=0.05, switch_prior=SWITCH_PRIOR)
    assert abs(post.switched["after_game_1"] - SWITCH_PRIOR) < 0.05


def test_viterbi_follows_clear_serves() -> None:
    """Serves that clearly name each winner: A wins 3, B wins 2, as the next serves say."""
    winners = play(("A", 3), ("B", 2))
    path = viterbi(serves(winners), serve_eps=0.05)
    assert [d.winner for d in path[:5]] == winners
    assert path_games(path[:5]) == [(1, 3, 2, False)]


def test_answers_clamp_the_decoder() -> None:
    rallies: list[DecoderRally] = [{}, {}, {}]
    path = viterbi([{}, {"winner": "B"}, {"counts": False}], Start(first_server="near"))
    assert [d.winner for d in path][1:] == ["B", None]
    post, _ = posteriors(
        [{}, {"winner": "B"}, {"counts": False}], Start(first_server="near")
    )
    assert post[1]["far"] == 1.0 and post[2][None] == 1.0
    post, _ = posteriors([{}, {"counts": True}], Start(first_server="near"))
    assert post[1][None] == 0.0
    hidden_point: DecoderRally = {"p_hidden": 1.0, "hidden_winner": "B"}
    path = viterbi([*rallies, hidden_point], Start(first_server="near"))
    hidden = path[-1].hidden
    assert hidden is not None and hidden.winner == "B"
