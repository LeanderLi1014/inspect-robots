### Changed: the pour brief is condensed by deleting duplicates, not rules

The pour brief had grown to 8185 characters against the 8192 the agent accepts -
seven characters of slack. Every edit from here was a `ConfigError` raised before
Isaac booted, i.e. minutes of GPU startup lost to a text change, and no test
protected the headroom (the only one asserted the API limit itself).

It is now 6579 (-19.6%), with 1613 characters of room and a new test that pins a
6800 ceiling so it cannot creep back. Nothing was dropped that changes a
decision - every sentence deleted was already being said by something else that
is always in context:

* the `servo_grasp` / `set_roi` tool descriptions, which spell out the side-grasp
  staging, the "do not send your own close" rule, the refusal behaviour and the
  window clamp - so the brief keeps only what the tool does NOT say (the approach
  axis, the seating read, the cut margin);
* the governor's own refusal texts, which name the cap that was just exceeded -
  so the brief states the five caps once instead of explaining each twice;
* PROCEDURE steps 3, 4 and 8, which repeated `POUR_NOTES` almost verbatim, and
  the "CLOSE (top grasp only)" stage, which duplicated the tool description on a
  path the pour never takes;
* the rationale clauses ("so parcels drop in rather than bounce out", "the
  command is held a beat so the pads can travel", "run13's rim landing").

The rules that survive are the ones no message states: roll, not pitch; the mouth
lands +y of the pads; stop when parcels leave the mouth, one more 0.15 rad when a
settle sheds nothing; judge a grip by motion; keep the grasp tilt. The 13 phrases
the tests pin as decision rules are all still there, and the two tests that ban
stale constants (43-49 mm, 1.35 rad / 64 deg, ~4.2, "aim ~0.1 under") still pass.

Not yet re-run in simulation: text-only change, no code path touched, but the
next run has to confirm the model still finds the roll and the stop condition.
