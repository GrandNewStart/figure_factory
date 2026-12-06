# Pending issues

Open questions to come back to. Each entry says what is open, what we know, and how to settle it.

## 1. Character sheet: does the LLM need the whole history? (2026-12-06)

**Where:** `agent.build_character` (`ff/agent.py`), called by the identity step (§3.1).

**Now:** on every adjust the LLM gets the whole `character_history` (the request, then every adjust, oldest first)
**and** the sheet built before the newest adjust (`current`), and rebuilds the sheet from both.

**Question:** would the current sheet plus the newest adjust be enough?

**For keeping the history:**

- No compounding loss: the sheet is the LLM's own summary. A detail one rebuild drops (freckles, a necklace) would be
  gone for good if the next rebuild saw only that sheet; with the history it comes back from the user's own words.
- Adjusts that refer to earlier entries ("go back to the hair from the request", "undo the last change") need them.
- Reference mode: the request's wording keeps winning over what the upload shows.

**For the sheet only:**

- Shorter, simpler input; no chance of an overridden older entry coming back. (The "later entry wins" rule guards
  against that, and it held in the photo → anime → bald man → photo test of 2026-12-05.)

**Cost of the history:** one short line per adjust (tens of tokens), small next to the system prompt and, in reference
mode, the image.

**Not measured.** Expected: little difference over 2–3 adjusts, a growing advantage for the history over long
sequences or with "go back to …" feedback.

**To settle it:** an A/B with the real LLM on several long adjust sequences (e.g. 6–8 adjusts, including a revert and
a detail mentioned only in the request): history + sheet vs sheet + newest adjust. Compare which requested details
survive in the final sheet and whether any overridden value comes back.

## 2. Left turnaround view: the prompt is not mirrored (2026-12-06)

**Where:** `turnaround.generate_views` (`ff/turnaround.py`), the left view (§3.1, "Left profile").

**Now:** the left view is generated from the **flipped** identity image (as a right profile) and flipped back. The
prompt is the same as for the right view: the character's description, unchanged.

**Problem:** a description that names a side contradicts the flipped image. "A scar on her left cheek" stays "left"
in the prompt, while the flipped reference shows the scar on the right cheek. The model then has to choose, and the
scar can end on the wrong side, on both sides or disappear. Only side-specific wording is affected (left/right
cheek, hand, shoulder, parting, a watch on one wrist…); details visible in the front image without a side named in
the text are fine.

**Possible fix:** for the flipped generation, swap "left" and "right" in the description (the person's own sides), or
have the LLM rewrite the description for the mirrored person. Watch for wording where a swap is wrong (e.g. "left"
meaning "remaining").

**To settle it:** an identity with a clearly side-specific feature named in the request (scar on the left cheek, watch
on the right wrist, hair parted on the left): generate the left view with and without the swap, a few seeds each, and
check where the feature lands.
