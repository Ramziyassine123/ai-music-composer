"""Chord vocabulary, parsing and key estimation for the chord-progression model.

A chord is a root plus a quality. Everything the model sees is *relative to the
key's tonic* (degree 0 = the key's home chord), so one progression pattern is
learned once and can be played in any key, just as the melody model works in C.

Token ids: 0 = padding, 1 = START, 2 = END, then one id per (degree, quality):
    id = FIRST_CHORD + degree * len(QUALITIES) + quality_index
"""
import re
from typing import List, Optional, Sequence, Tuple

import numpy as np

# Bump if the chord vocabulary or the model's inputs change, so a model trained
# in an old format is refused instead of producing nonsense
CHORD_FORMAT = 2

PAD, START, END = 0, 1, 2

# What kind of section a theme is. Real songs treat them differently (indie
# intros start on the home chord 80% of the time, choruses 41%, bridges 27%;
# outros end on it 46% of the time against 30% for verses), so the model is
# told the kind of section it is writing. Anything else (solos, interludes,
# classical phrases) is "other".
SECTION_KINDS = ['intro', 'verse', 'chorus', 'bridge', 'outro', 'other']
MAX_THEME_LENGTH = 12
# One conditioning input carries both the section kind and the theme length
EXTRA_SIZE = len(SECTION_KINDS) * (MAX_THEME_LENGTH + 1)


def kind_index(part: str) -> int:
    """Index of a section kind from a name such as 'verse' (unknown -> 'other')"""
    return SECTION_KINDS.index(part) if part in SECTION_KINDS else SECTION_KINDS.index('other')


def extra_index(kind: int, length: int) -> int:
    return kind * (MAX_THEME_LENGTH + 1) + length
FIRST_CHORD = 3

# The chord types the model knows. Extended chords in the data (9ths, 13ths,
# add9...) are folded into the nearest of these.
QUALITIES = ['maj', 'min', 'dim', 'aug', 'sus', 'dom7', 'maj7', 'min7', 'hdim7', 'dim7']
Q_INDEX = {q: i for i, q in enumerate(QUALITIES)}
VOCAB_SIZE = FIRST_CHORD + 12 * len(QUALITIES)

# Semitones above the root
INTERVALS = {
    'maj': (0, 4, 7), 'min': (0, 3, 7), 'dim': (0, 3, 6), 'aug': (0, 4, 8),
    'sus': (0, 5, 7),
    'dom7': (0, 4, 7, 10), 'maj7': (0, 4, 7, 11), 'min7': (0, 3, 7, 10),
    'hdim7': (0, 3, 6, 10), 'dim7': (0, 3, 6, 9),
}
# Chord types written with four notes, and the three-note chord they reduce to
TRIAD_OF = {'dom7': 'maj', 'maj7': 'maj', 'min7': 'min', 'hdim7': 'dim', 'dim7': 'dim'}

NOTE_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
FLAT_NAMES = ['C', 'Db', 'D', 'Eb', 'E', 'F', 'Gb', 'G', 'Ab', 'A', 'Bb', 'B']
NAME_TO_PC = {'C': 0, 'D': 2, 'E': 4, 'F': 5, 'G': 7, 'A': 9, 'B': 11}
SUFFIX = {'maj': '', 'min': 'm', 'dim': 'dim', 'aug': 'aug', 'sus': 'sus4',
          'dom7': '7', 'maj7': 'maj7', 'min7': 'm7', 'hdim7': 'm7b5', 'dim7': 'dim7'}

# Triad quality on each degree of a key (used to resolve power chords, which
# have no third, and to pick a sensible quality)
DIATONIC_TRIAD = {
    'major': {0: 'maj', 2: 'min', 4: 'min', 5: 'maj', 7: 'maj', 9: 'min', 11: 'dim'},
    'minor': {0: 'min', 2: 'dim', 3: 'maj', 5: 'min', 7: 'min', 8: 'maj', 10: 'maj'},
}


def chord_token(degree: int, quality: str) -> int:
    return FIRST_CHORD + (degree % 12) * len(QUALITIES) + Q_INDEX[quality]


def token_chord(token: int) -> Tuple[int, str]:
    """(degree, quality) of a chord token"""
    index = token - FIRST_CHORD
    return index // len(QUALITIES), QUALITIES[index % len(QUALITIES)]


def is_chord(token: int) -> bool:
    return token >= FIRST_CHORD


def parse_chordonomicon(name: str) -> Optional[Tuple[int, str]]:
    """(root pitch class, quality) of a Chordonomicon chord such as 'Fs7',
    'Bbmin7' or 'A/Cs'. 's' marks a sharp and 'b' a flat. Power chords (no
    third) come back with quality 'power' for the caller to resolve."""
    match = re.match(r'^([A-G])(.*)$', name.split('/')[0])
    if not match:
        return None
    letter, rest = match.groups()
    root = NAME_TO_PC[letter]
    if rest.startswith('s') and not rest.startswith('sus'):
        root, rest = root + 1, rest[1:]
    elif rest.startswith('b'):
        root, rest = root - 1, rest[1:]
    root %= 12

    extended = any(x in rest for x in ('7', '9', '11', '13'))
    if rest in ('no3d', '5'):
        quality = 'power'
    elif 'sus' in rest:
        quality = 'sus'
    elif rest.startswith('dim'):
        quality = 'dim7' if extended else 'dim'
    elif rest.startswith('aug'):
        quality = 'aug'
    elif rest.startswith('min'):
        if 'maj' in rest[3:]:
            quality = 'min'
        else:
            quality = 'min7' if extended else 'min'
    elif rest.startswith('maj'):
        quality = 'maj7' if extended else 'maj'
    elif extended and not rest.startswith('add'):
        quality = 'dom7'
    else:
        quality = 'maj'
    return root, quality


def chord_pitch_classes(root: int, quality: str) -> List[int]:
    return [(root + i) % 12 for i in INTERVALS[quality]]


# --- key estimation -------------------------------------------------------
# Krumhansl-Schmuckler profiles (how much each pitch class suggests a key)
_KS_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_KS_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


def estimate_key(chords: Sequence[Tuple[int, str]], first_bonus: float = 0.3,
                 last_bonus: float = 0.1, tonic_weight: float = 0.5
                 ) -> Tuple[int, str]:
    """Best-guess (tonic pitch class, 'major'|'minor') from a chord sequence.

    Combines the notes the chords contain (Krumhansl-Schmuckler) with where
    the song starts and ends and how often the candidate home chord appears,
    because notes alone cannot tell a major key from its relative minor.
    Power chords are skipped for the note profile (they have no third).
    """
    weights = np.zeros(12)
    for root, quality in chords:
        if quality == 'power':
            weights[root] += 1
            weights[(root + 7) % 12] += 1
        else:
            for pc in chord_pitch_classes(root, quality):
                weights[pc] += 1
    if weights.sum() == 0:
        return 0, 'major'

    roots = [root for root, _ in chords]
    best, best_score = (0, 'major'), -9.0
    for tonic in range(12):
        share = sum(r == tonic for r in roots) / len(roots)
        for mode, profile in (('major', _KS_MAJOR), ('minor', _KS_MINOR)):
            score = np.corrcoef(weights, np.roll(profile, tonic))[0, 1]
            score += tonic_weight * share
            score += first_bonus * (roots[0] == tonic) + last_bonus * (roots[-1] == tonic)
            if score > best_score:
                best, best_score = (tonic, mode), score
    return best


def to_relative(chords: Sequence[Tuple[int, str]], tonic: int, mode: str
                ) -> List[Tuple[int, str]]:
    """Chords as (degree above the tonic, quality); power chords take the
    quality their degree has in the key (or major if it is not in the key)."""
    out = []
    for root, quality in chords:
        degree = (root - tonic) % 12
        if quality == 'power':
            quality = DIATONIC_TRIAD[mode].get(degree, 'maj')
        out.append((degree, quality))
    return out


# --- naming and seventh chords --------------------------------------------
def chord_name(root_pc: int, quality: str, use_flats: bool = False) -> str:
    names = FLAT_NAMES if use_flats else NOTE_NAMES
    return names[root_pc % 12] + SUFFIX[quality]


def chord_label(tonic: int, degree: int, quality: str, mode: str,
                flats: Optional[bool] = None) -> str:
    """Chord name spelled the way a musician would for this key.

    flats=True/False forces flats (Bb) or sharps (A#), which is how the page
    follows the key the user picked (F# gives sharps, Eb gives flats). Left as
    None, flattened degrees (b2, b3, b6, b7) get flats, the raised fourth a
    sharp, and the rest follow the key's own accidentals."""
    root = (tonic + degree) % 12
    if flats is None:
        if degree in (1, 3, 8, 10):
            flats = True
        elif degree == 6:
            flats = False
        else:
            flats = prefer_flats(tonic, mode)
    return chord_name(root, quality, flats)


def prefer_flats(tonic: int, mode: str) -> bool:
    """Spell chords with flats (Bb) rather than sharps (A#) in this key?
    True for F, Bb, Eb, Ab, Db, Gb major and their relative minors."""
    flat_majors = {5, 10, 3, 8, 1, 6}
    relative_major = tonic if mode == 'major' else (tonic + 3) % 12
    return relative_major in flat_majors

# Major triads on these degrees are dominant-type chords (V, bVII, and the
# secondary dominants V/V, V/vi, V/ii) and take a flat seventh; on the others
# a major seventh sounds right
_DOM7_DEGREES = {
    'major': {7, 10, 2, 4, 9, 11},
    'minor': {7, 10, 2, 4},
}


def add_seventh(degree: int, quality: str, mode: str, style: str) -> str:
    """The four-note version of a three-note chord.

    The model only learned sevenths where the data had them; this lets the
    user ask for four-note chords everywhere. In blues the I, IV and V are
    all dominant sevenths.
    """
    if quality in ('maj',):
        if style == 'blues' or degree in _DOM7_DEGREES[mode]:
            return 'dom7'
        return 'maj7'
    if quality == 'min':
        return 'min7'
    if quality == 'dim':
        return 'hdim7' if mode == 'major' else 'dim7' if degree == 11 else 'hdim7'
    if quality == 'sus':
        return 'sus'          # a suspended chord stays as it is
    return quality            # aug and chords that already have a seventh
