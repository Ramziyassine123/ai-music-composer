"""Writing and varying one chord theme (the building block of every structure).

sample_theme asks the model for a theme of a given length, kind (verse, chorus,
...), style and mode, under a few rules so it stays a *theme*: it starts where
the section's role says (usually the home chord), uses at most a handful of
different chords (70% of real song sections use four or fewer), never repeats a
root twice in a row, and ends where the role says (usually away from home, so
it leads back into the start). vary swaps some chords for close relatives so
a repeat is recognisably the same but not identical. close_on_tonic and
with_chord_size finish the job. Putting themes together into a whole song is
chord_form.py.
"""
import random
from typing import List, Optional, Tuple

import torch

import chords as C

# Chords that can open a theme (the home chord) in each mode
TONIC_QUALITIES = {'major': ('maj', 'maj7'), 'minor': ('min', 'min7')}

# Close relatives each chord can be swapped for when varying a repeat,
# keyed by (degree above the tonic, quality)
SUBSTITUTES = {
    'major': {
        (0, 'maj'): [(9, 'min'), (0, 'maj7')],
        (5, 'maj'): [(2, 'min'), (5, 'maj7')],
        (7, 'maj'): [(7, 'dom7'), (11, 'dim')],
        (7, 'dom7'): [(7, 'maj'), (11, 'hdim7')],
        (9, 'min'): [(5, 'maj'), (0, 'maj')],
        (2, 'min'): [(5, 'maj'), (2, 'min7')],
        (4, 'min'): [(0, 'maj'), (9, 'min')],
        (0, 'dom7'): [(5, 'dom7')],
        (5, 'dom7'): [(0, 'dom7')],
    },
    'minor': {
        (0, 'min'): [(3, 'maj'), (0, 'min7')],
        (5, 'min'): [(8, 'maj'), (5, 'min7')],
        (7, 'min'): [(7, 'dom7'), (7, 'maj')],
        (7, 'maj'): [(7, 'dom7'), (7, 'min')],
        (7, 'dom7'): [(7, 'maj'), (2, 'dim')],
        (8, 'maj'): [(5, 'min'), (8, 'maj7')],
        (3, 'maj'): [(0, 'min'), (3, 'maj7')],
        (10, 'maj'): [(3, 'maj'), (10, 'dom7')],
        (2, 'dim'): [(5, 'min')],
        (0, 'min7'): [(5, 'min7')],
        (5, 'min7'): [(0, 'min7')],
    },
}


def _tokens_where(predicate):
    return {t for t in range(C.FIRST_CHORD, C.VOCAB_SIZE) if predicate(*C.token_chord(t))}


def tonic_tokens(mode: str, style: str) -> set:
    qualities = set(TONIC_QUALITIES[mode])
    if style == 'blues':
        qualities.add('dom7' if mode == 'major' else 'min7')
    return _tokens_where(lambda d, q: d == 0 and q in qualities)


def sample_theme(model, device, style_index: int, mode_index: int, length: int,
                 style: str, mode: str, kind_index: int = 1, temperature: float = 0.9,
                 max_distinct: int = 5, first: str = 'tonic', last: str = 'away',
                 avoid_first_root: Optional[int] = None) -> List[int]:
    """Sample `length` chord tokens from the model.

    first: 'tonic' (start on the home chord) or 'away' (start anywhere else).
    last:  'away' (anything but the home chord), 'dominant' (a V chord) or 'free'.
    avoid_first_root: root (degree) the first chord must not have, so a theme
        does not open on the chord the previous theme ended on.
    """
    model.eval()
    all_chords = set(range(C.FIRST_CHORD, C.VOCAB_SIZE))
    home = _tokens_where(lambda d, q: d == 0)
    dominant = _tokens_where(lambda d, q: d == 7)
    start_set = tonic_tokens(mode, style)

    chosen: List[int] = []
    hidden = None
    previous = C.START
    mode_t = torch.tensor([mode_index], device=device)
    style_t = torch.tensor([style_index], device=device)
    length_t = torch.tensor([C.extra_index(kind_index, length)], device=device)

    with torch.no_grad():
        for position in range(length):
            output, hidden = model(torch.tensor([[previous]], device=device), hidden,
                                   mode_t, style_t, length_t)
            logits = output[0, -1] / temperature

            # Rules, from strictest to loosest. If a rule would leave no chord
            # to choose from, the loosest rules are dropped first.
            rules = []
            if chosen:
                # Not the same root again, even as a seventh: as plain triads
                # E and E7 would sound like a repeated chord
                same_root = _tokens_where(lambda d, q, root=C.token_chord(chosen[-1])[0]: d == root)
                rules.append(('no repeat', lambda s, r=same_root: s - r))
            if position == 0:
                if avoid_first_root is not None:
                    avoided = _tokens_where(lambda d, q: d == avoid_first_root)
                    rules.append(('join', lambda s, a=avoided: s - a))
                if first == 'tonic':
                    rules.append(('start', lambda s: s & start_set))
                elif first == 'away':
                    rules.append(('start', lambda s: s - home))
            if position == length - 1:
                if last == 'away':
                    rules.append(('end', lambda s: s - home))
                elif last == 'dominant':
                    # A V chord; if the chord before is already a V, anything
                    # but the home chord, so the theme still leads back
                    rules.append(('end', lambda s: (s & dominant) or (s - home)))
            if len(set(chosen)) >= max_distinct:
                rules.append(('palette', lambda s, used=set(chosen): s & used))

            allowed = set(all_chords)
            for _, rule in rules:
                narrowed = rule(allowed)
                if narrowed:
                    allowed = narrowed
            mask = torch.full_like(logits, float('-inf'))
            mask[list(allowed)] = 0
            probabilities = torch.softmax(logits + mask, dim=-1)
            token = torch.multinomial(probabilities, 1).item()
            chosen.append(token)
            previous = token
    return chosen


def vary(theme: List[int], mode: str, amount: float, rng: random.Random) -> List[int]:
    """Swap some inner chords for close relatives. amount is 0 (none) to 1
    (about half of the inner chords). The first and last chords stay, so the
    theme keeps its shape."""
    out = list(theme)
    table = SUBSTITUTES[mode]
    for i in range(1, len(out) - 1):
        if rng.random() >= 0.5 * amount:
            continue
        options = table.get(C.token_chord(out[i]))
        if not options:
            continue
        degree, quality = rng.choice(options)
        neighbours = {C.token_chord(out[i - 1])[0], C.token_chord(out[i + 1])[0]}
        if degree not in neighbours:
            out[i] = C.chord_token(degree, quality)
    return out


def close_on_tonic(theme: List[int], mode: str, style: str) -> List[int]:
    """End the theme on the home chord. If the chord before it is already the
    home chord, that one becomes a V (or IV if the one before is a V) so the
    ending is a cadence and no chord is doubled."""
    tonic_quality = 'maj' if mode == 'major' else 'min'
    if style == 'blues':
        tonic_quality = 'dom7' if mode == 'major' else 'min7'
    out = theme[:-1] + [C.chord_token(0, tonic_quality)]
    if len(out) >= 2 and C.token_chord(out[-2])[0] == 0:
        before = C.token_chord(out[-3])[0] if len(out) >= 3 else None
        if before != 7:
            quality = 'dom7' if style == 'blues' else 'maj'
            out[-2] = C.chord_token(7, quality)
        else:
            out[-2] = C.chord_token(5, 'maj' if mode == 'major' else 'min')
    return out


def with_chord_size(chord: Tuple[int, str], size: str, mode: str, style: str) -> Tuple[int, str]:
    """(degree, quality) as three-note ('triads') or four-note ('sevenths') chord"""
    degree, quality = chord
    if size == 'triads':
        return degree, C.TRIAD_OF.get(quality, quality)
    if quality in C.TRIAD_OF:          # the model already chose a seventh chord
        return degree, quality
    return degree, C.add_seventh(degree, quality, mode, style)
