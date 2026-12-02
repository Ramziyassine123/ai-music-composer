"""Turn a chord progression into playable MIDI: backing chords or arpeggios.

Voicing: each chord is played as one note per chord tone, placed so the notes
move as little as possible from the previous chord (smooth voice leading), with
the root an octave or two lower as a bass note. Two patterns:

  backing  - the chord held for its whole length (struck again halfway through
             a four-beat chord, more softly), with the bass underneath
  arpeggio - the chord tones played one after another, up and back down, in
             eighth notes, with the bass held underneath
"""
import itertools
from typing import List, Optional, Sequence, Tuple

import pretty_midi

import chords as C

LOW, HIGH = 52, 76          # range the chord tones are placed in (E3 - E5)
PATTERNS = ('backing', 'arpeggio')


def voicing(pitch_classes: Sequence[int], previous: Optional[List[int]]) -> List[int]:
    """One note per pitch class in LOW..HIGH, closest to the previous voicing"""
    options = [[p for p in range(LOW, HIGH + 1) if p % 12 == pc] for pc in pitch_classes]
    best, best_cost = None, None
    for combo in itertools.product(*options):
        notes = sorted(combo)
        if notes[-1] - notes[0] > 14:                 # keep the chord compact
            continue
        if previous:
            cost = sum(min(abs(n - p) for p in previous) for n in notes)
        else:
            cost = abs(sum(notes) / len(notes) - 62)  # first chord: around D4
        if best_cost is None or cost < best_cost:
            best, best_cost = notes, cost
    return best or sorted(options[0][:1])


def render(progression: Sequence[Tuple[int, str]], pattern: str = 'backing',
           bpm: float = 90, beats_per_chord: int = 4,
           melody: Optional[Sequence[pretty_midi.Note]] = None,
           melody_program: int = 73) -> pretty_midi.PrettyMIDI:
    """progression: (absolute root pitch class, quality) for each chord.
    melody: optional notes (see chord_melody.py), added as a second instrument."""
    midi = pretty_midi.PrettyMIDI(initial_tempo=bpm)
    piano = pretty_midi.Instrument(program=0, name='Chords')
    beat = 60.0 / bpm
    length = beats_per_chord * beat

    previous = None
    for i, (root, quality) in enumerate(progression):
        start = i * length
        pcs = C.chord_pitch_classes(root, quality)
        notes = voicing(pcs, previous)
        previous = notes
        bass = 36 + root                                   # C2 .. B2

        piano.notes.append(pretty_midi.Note(velocity=72, pitch=bass, start=start,
                                            end=start + length * 0.97))
        if pattern == 'arpeggio':
            step = beat / 2                                # eighth notes
            cycle = list(range(len(notes))) + list(range(len(notes) - 2, 0, -1))
            for k in range(beats_per_chord * 2):
                t = start + k * step
                velocity = 70 if k % 4 == 0 else 58
                piano.notes.append(pretty_midi.Note(
                    velocity=velocity, pitch=notes[cycle[k % len(cycle)]],
                    start=t, end=t + step * 1.6))
        else:
            for pitch in notes:
                piano.notes.append(pretty_midi.Note(velocity=60, pitch=pitch, start=start,
                                                    end=start + length * 0.97))
            if beats_per_chord >= 4:                       # gentle second strike
                mid = start + length / 2
                for pitch in notes:
                    piano.notes.append(pretty_midi.Note(velocity=46, pitch=pitch, start=mid,
                                                        end=start + length * 0.97))
    midi.instruments.append(piano)
    if melody:
        lead = pretty_midi.Instrument(program=melody_program, name='Melody')
        lead.notes.extend(melody)
        midi.instruments.append(lead)
    return midi
