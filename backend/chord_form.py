"""Song structure: turn a list of sections into a whole chord progression.

A *section spec* names a theme (sections with the same name reuse one theme,
with variation on repeats), says what kind of section it is (intro, verse,
chorus, bridge, outro, or a letter such as A, B, C for classical forms), how
long it is, and what key it is in relative to the piece's key.

Presets (verse-chorus songs, a bridge, binary, ternary, rondo, theme and
variations, a period, the 12-bar blues ...) are just lists of section specs, and
the custom builder in the app sends such a list directly.

How a section is written follows its kind, using what real songs do (indie
intros start on the home chord 80% of the time, choruses 41%, bridges 27%):
  intro   starts on home, ends on the dominant (leads into the verse)
  verse   starts on home, ends away from it
  chorus  starts anywhere but where the last section ended, ends away from home
  bridge  starts away from home, ends on the dominant
  outro   starts anywhere, and the piece closes on the home chord
  A       like a verse;  B, C, D...  like a bridge (contrast, then lead back)
"""
import collections
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch

import chord_theme
import chords as C

MAX_TOTAL_CHORDS = 128

KEY_CHANGES = ('same', 'relative', 'parallel', 'dominant', 'subdominant', 'up_step')
SECTION_NAMES = ('intro', 'verse', 'chorus', 'bridge', 'outro', 'A', 'B', 'C', 'D', 'E', 'F')

# (how the section opens, how it ends) by section name
RULES = {
    'intro': ('tonic', 'dominant'),
    'verse': ('tonic', 'away'),
    'chorus': ('free', 'away'),
    'bridge': ('away', 'dominant'),
    'outro': ('free', 'away'),
    'A': ('tonic', 'away'),
}
CONTRAST = ('away', 'dominant')      # B, C, D...


@dataclass
class SectionSpec:
    name: str                          # one of SECTION_NAMES
    length: int = 4                    # chords in the theme
    key: str = 'same'                  # one of KEY_CHANGES
    cadence: Optional[str] = None      # 'half' (end on V) or 'authentic' (end on the home chord)
    vary: Optional[float] = None       # variation on repeats; None = the user's slider


@dataclass
class Built:
    label: str                         # e.g. "Chorus" or "Bridge [C major]"
    name: str
    tokens: List[int]
    offset: int                        # semitones of this section's key above the piece's key
    mode: str
    base: Optional[List[int]] = None   # the theme as first written, before variation and cadences


def change_key(key: str, mode: str) -> Tuple[int, str]:
    """(semitones above the piece's tonic, mode) of a section's key"""
    other = 'minor' if mode == 'major' else 'major'
    return {
        'same': (0, mode),
        'relative': (9, other) if mode == 'major' else (3, other),
        'parallel': (0, other),
        'dominant': (7, mode),
        'subdominant': (5, mode),
        'up_step': (2, mode),
    }[key]


# --- presets ---------------------------------------------------------------
# id -> (label, group, whether the "repeats" setting applies)
PRESETS = {
    'loop': ('Loop (one theme repeated)', 'any', True),
    'ab': ('A-B (verse, chorus)', 'any', True),
    'aaba': ('A-A-B-A (32-bar song form)', 'any', True),
    'verse_chorus': ('Verse - Chorus', 'song', True),
    'song': ('Intro - Verse - Chorus - Verse - Chorus - Outro', 'song', False),
    'song_bridge': ('Intro - Verse - Chorus - Verse - Chorus - Bridge - Chorus - Outro', 'song', False),
    'blues12': ('12-bar blues', 'blues', True),
    'binary': ('Binary (A B)', 'classical', False),
    'ternary': ('Ternary (A B A)', 'classical', False),
    'rondo': ('Rondo (A B A C A)', 'classical', False),
    'variations': ('Theme and variations (A A\' A\'\' A\'\'\')', 'classical', False),
    'period': ('Period (question, answer)', 'classical', False),
    'custom': ('Custom', 'any', False),
}


def preset(form: str, theme_length: int, mode: str, repeats: int) -> List[SectionSpec]:
    n = theme_length
    S = SectionSpec
    related = 'relative' if mode == 'minor' else 'dominant'
    if form == 'loop':
        return [S('A', n) for _ in range(repeats)]
    if form == 'ab':
        return [S(x, n) for _ in range(repeats) for x in ('A', 'B')]
    if form == 'aaba':
        return [S(x, n) for _ in range(repeats) for x in ('A', 'A', 'B', 'A')]
    if form == 'verse_chorus':
        return [S(x, n) for _ in range(repeats) for x in ('verse', 'chorus')]
    intro, outro = min(n, 4), min(n, 8)
    if form == 'song':
        return [S('intro', intro), S('verse', n), S('chorus', n), S('verse', n),
                S('chorus', n), S('outro', outro)]
    if form == 'song_bridge':
        return [S('intro', intro), S('verse', n), S('chorus', n), S('verse', n),
                S('chorus', n), S('bridge', n), S('chorus', n), S('outro', outro)]
    if form == 'binary':
        return [S('A', n, cadence='half'), S('B', n, cadence='authentic')]
    if form == 'ternary':
        return [S('A', n), S('B', n, key=related), S('A', n, cadence='authentic')]
    if form == 'rondo':
        contrast = 'relative' if mode == 'major' else 'subdominant'
        return [S('A', n), S('B', n, key=related), S('A', n), S('C', n, key=contrast),
                S('A', n, cadence='authentic')]
    if form == 'variations':
        return [S('A', n), S('A', n, vary=0.4), S('A', n, vary=0.7), S('A', n, vary=1.0)]
    if form == 'period':
        return [S('A', n, cadence='half'), S('A', n, cadence='authentic', vary=0.0)]
    raise ValueError(f"Unknown form: {form}")


# --- the 12-bar blues -------------------------------------------------------
# Chord lengths are lost in the chord data, so this form is a template: one
# chord per bar. Majors use dominant sevenths, minors use minor sevenths.
BLUES_MAJOR = [(0, 'dom7')] * 4 + [(5, 'dom7')] * 2 + [(0, 'dom7')] * 2 + \
              [(7, 'dom7'), (5, 'dom7'), (0, 'dom7'), (7, 'dom7')]
BLUES_MINOR = [(0, 'min7')] * 4 + [(5, 'min7')] * 2 + [(0, 'min7')] * 2 + \
              [(8, 'dom7'), (7, 'dom7'), (0, 'min7'), (7, 'dom7')]


def blues12(mode: str, repeats: int, variation: float, rng: random.Random) -> List[Built]:
    """`repeats` choruses of twelve bars. Later choruses get the usual variations:
    the "quick change" (IV in bar 2) and a different turnaround, each with a
    chance set by the variation slider. The last bar of the piece is the home chord."""
    base = BLUES_MAJOR if mode == 'major' else BLUES_MINOR
    home = (0, 'dom7' if mode == 'major' else 'min7')
    subdominant = (5, base[4][1])
    out = []
    for i in range(repeats):
        bars = list(base)
        if i and rng.random() < variation:
            bars[1] = subdominant                         # quick change
        if i and rng.random() < variation:
            bars[10], bars[11] = (7, 'dom7'), (5, base[4][1])    # turnaround through IV
        if i == repeats - 1:
            bars[-1] = home                               # finish on the home chord
        out.append(Built('12-bar blues', 'blues12', [C.chord_token(d, q) for d, q in bars], 0, mode,
                         [C.chord_token(d, q) for d, q in base]))
    return out


# --- cadences ---------------------------------------------------------------
def end_on_dominant(theme: List[int], mode: str, style: str) -> List[int]:
    """Half cadence: the theme ends on V. If the chord before is already a V it
    is replaced by another chord of the key (IV, vi, ii ... the first one that
    is not the same as the chord before it), so no chord is doubled."""
    quality = 'dom7' if style == 'blues' else 'maj'
    out = theme[:-1] + [C.chord_token(7, quality)]
    if len(out) >= 2 and C.token_chord(out[-2])[0] == 7:
        before = C.token_chord(out[-3])[0] if len(out) >= 3 else None
        triads = C.DIATONIC_TRIAD[mode]
        for degree in (5, 9 if mode == 'major' else 8, 2, 4 if mode == 'major' else 3):
            if degree != before:
                out[-2] = C.chord_token(degree, triads.get(degree, 'maj'))
                break
    return out


def apply_cadence(theme: List[int], cadence: Optional[str], mode: str, style: str) -> List[int]:
    if cadence == 'half':
        return end_on_dominant(theme, mode, style)
    if cadence == 'authentic':
        return chord_theme.close_on_tonic(theme, mode, style)
    return theme


# --- building the progression -----------------------------------------------
def _rules(name: str) -> Tuple[str, str]:
    return RULES.get(name, CONTRAST)


def _abs_root(token: int, offset: int) -> int:
    return (offset + C.token_chord(token)[0]) % 12


def build_progression(model, device, style: str, mode: str, specs: List[SectionSpec],
                      variation: float, temperature: float = 0.9,
                      styles: Optional[List[str]] = None, modes: Optional[List[str]] = None,
                      seed: Optional[int] = None) -> List[Built]:
    """Write a theme for every distinct section name, lay the sections out,
    vary the repeats, and finish on the home chord."""
    styles = styles or ['classical', 'indie', 'blues']
    modes = modes or ['major', 'minor']
    rng = random.Random(seed)
    if seed is not None:
        torch.manual_seed(seed)       # the model's sampling uses torch's random numbers
    s_i = styles.index(style)

    themes: Dict[Tuple[str, str], List[int]] = {}
    seen = collections.Counter()
    built: List[Built] = []
    previous_root = None              # absolute root (relative to the piece's tonic) of the last chord

    for spec in specs:
        offset, sec_mode = change_key(spec.key, mode)
        ident = (spec.name, sec_mode, spec.length)
        if ident not in themes:
            first, last = _rules(spec.name)
            avoid = None if previous_root is None else (previous_root - offset) % 12
            # classical themes were never labelled with a kind, so they always use "other"
            kind = C.kind_index(spec.name) if style != 'classical' else C.kind_index('other')
            themes[ident] = chord_theme.sample_theme(
                model, device, s_i, modes.index(sec_mode), spec.length, style, sec_mode,
                kind, temperature, first=first, last=last, avoid_first_root=avoid)
        theme = themes[ident]
        count = seen[ident]
        seen[ident] += 1
        amount = variation if spec.vary is None else spec.vary
        if count and amount > 0:
            theme = chord_theme.vary(theme, sec_mode, amount, rng)
        theme = apply_cadence(theme, spec.cadence, sec_mode, style)

        label = spec.name.capitalize() if spec.name in C.SECTION_KINDS else spec.name
        built.append(Built(label, spec.name, theme, offset, sec_mode, list(themes[ident])))
        previous_root = _abs_root(theme[-1], offset)

    # the whole piece ends on the home chord of its last section
    last = built[-1]
    last.tokens = chord_theme.close_on_tonic(last.tokens, last.mode, style)
    _repair_joins(built)
    return built


def _repair_joins(built: List[Built]) -> None:
    """Sections that reuse a theme can end on the very chord the next one opens
    with (especially after a key change). Swap the earlier one's last chord for
    a close relative, or any other chord of its key, whose root differs from both
    the chord that follows and the one before."""
    for current, following in zip(built, built[1:]):
        end, start = current.tokens[-1], following.tokens[0]
        start_root = _abs_root(start, following.offset)
        if _abs_root(end, current.offset) != start_root:
            continue
        degree, quality = C.token_chord(end)
        before = _abs_root(current.tokens[-2], current.offset) if len(current.tokens) > 1 else None
        triads = C.DIATONIC_TRIAD[current.mode]
        options = list(chord_theme.SUBSTITUTES[current.mode].get((degree, quality), []))
        options += [(d, triads.get(d, 'maj')) for d in (7, 5, 9 if current.mode == 'major' else 8,
                                                         2, 4 if current.mode == 'major' else 3, 10)]
        for d, q in options:
            root = (current.offset + d) % 12
            if root != start_root and root != before:
                current.tokens[-1] = C.chord_token(d, q)
                break
