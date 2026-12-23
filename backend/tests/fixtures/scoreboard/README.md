# Shared fixture: what the scoreboard shows

`boards.json` is owned by the backend: `tests/scoring/test_scoreboard.py` builds it
from a decoded match (`app/scoring/scoreboard.py`, the rule exports draw with) and
checks it is up to date. The frontend keeps a copy at
`tests/fixtures/scoreboard/boards.json`, checked by `src/components/Score/score.test.ts`
against its own `boardAt()` (the editor's preview and the Highlights board), so the
app and the export can't disagree about the score at a moment.

The rule: nothing before the match's first rally; during a rally the score going into
it; from its end the score after it; after a game's last point that game's final score
(with the games count updated) until the next rally starts, then 0-0 in the new game;
after the match its final score, no serving dot. A missed point counts from the start
of the rally after it.

After changing the rule: `UPDATE_SCOREBOARD_FIXTURE=1 uv run pytest
tests/scoring/test_scoreboard.py`, copy the file to the frontend unchanged, run both
tests.
