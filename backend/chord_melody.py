"""A melody that follows the chords.

The melody comes from the melody model that is already trained (it learned how
real tunes move: mostly by step, with the occasional leap), steered by the chords
while it is being written:

  * on a strong beat (beats 1 and 3 of a bar) only notes of the chord that is
    playing are allowed, and a note still ringing from before may only carry
    over if it belongs to the new chord;
  * between strong beats any note of the chord or the key's scale is allowed,
    as a passing note (plus the blues notes in blues, and the leading tone in
    minor), except the note that would turn the chord into its opposite (the
    major third over a minor chord, the minor third over a major one);
  * "busyness" decides how often a note may start (every beat, every half beat
    or every quarter of a beat);
  * the whole piece ends on one long home note.

Like the chords, the melody has structure. It is written once per *theme*, so a
section that returns plays the same melody. If Variation changed a chord of the
returning section, the notes that no longer fit are moved to the nearest note
that does, which is also how melodies follow chord substitutions in real music.
The melody is written in C for the section's key and moved to the real key at
the end, as the chords are.
"""
import random
from typing import Dict, List, Optional, Sequence, Set, Tuple

import pretty_midi
import torch

import chord_theme
import chords as C
from midi_utils import SCALES, STYLES

STEPS_PER_BEAT = 4         # the melody model's steps: sixteenth notes
STRONG_EVERY = 8           # steps between strong beats (beats 1 and 3)
MELODY_PROGRAM = 73        # flute, for programs that play the MIDI file
SEED_PITCH = 72            # the note the model "starts from" (C5, in C)

# A note may only start every n steps
BUSYNESS = {'sparse': 4, 'normal': 2, 'busy': 1}
# Octaves are added to the melody (the chords sit around E3-E5)
REGISTER = {'low': -12, 'mid': 0, 'high': 12}

# Notes that may pass between chord tones, besides the key's scale
PASSING_EXTRA = {
    ('any', 'major'): set(),
    ('any', 'minor'): {11},                 # the leading tone
    ('blues', 'major'): {3, 6, 10},         # blue notes: flat 3rd, flat 5th, flat 7th
    ('blues', 'minor'): {6, 11},
}


def chord_pcs(chord: Tuple[int, str]) -> Set[int]:
    """Pitch classes of a chord, in the key's own terms (0 = the tonic)"""
    degree, quality = chord
    return {(degree + i) % 12 for i in C.INTERVALS[quality]}


MINOR_CHORDS = {'min', 'min7', 'hdim7', 'dim', 'dim7'}
MAJOR_CHORDS = {'maj', 'maj7', 'dom7', 'aug'}


def clashing_third(chord: Tuple[int, str], style: str) -> Optional[int]:
    """The note that would turn the chord into its opposite: the major third
    over a minor chord, the minor third over a major chord. A passing note on it
    sounds like the wrong chord (a D#m with an F## sounds like D# major), so it
    is never allowed. Blues is the exception: the flat third over a major chord
    is the blue note."""
    degree, quality = chord
    if quality in MINOR_CHORDS:
        return (degree + 4) % 12
    if quality in MAJOR_CHORDS and style != 'blues':
        return (degree + 3) % 12
    return None


def passing_notes(style: str, mode: str) -> Set[int]:
    scale = {s % 12 for s in SCALES[mode]}
    extra = PASSING_EXTRA.get((style, mode)) or PASSING_EXTRA[('any', mode)]
    return scale | extra


class MelodyWriter:
    def __init__(self, model, processor, device):
        self.model, self.proc, self.device = model, processor, device
        self.first = processor.SPECIAL_TOKENS
        self.hold, self.rest = processor.HOLD_TOKEN, processor.REST_TOKEN
        self.pitch_tokens = list(range(self.first, processor.vocab_size))
        self.pc = {t: processor.token_to_pitch(t) % 12 for t in self.pitch_tokens}

    # -- writing a theme's melody --------------------------------------------
    def _step_ban(self, bars: List[Set[int]], passing: Set[int], clash: List[Optional[int]],
                  steps_per_chord: int, grid: int):
        proc = self.proc

        def ban(step, generated):
            bar = min(step // steps_per_chord, len(bars) - 1)
            position = step % steps_per_chord
            strong = position % STRONG_EVERY == 0
            banned = [proc.START_TOKEN, proc.END_TOKEN]
            if position % grid != 0:
                banned += self.pitch_tokens                   # no new note here
            else:
                allowed = bars[bar] if strong else (bars[bar] | passing) - {clash[bar]}
                banned += [t for t in self.pitch_tokens if self.pc[t] not in allowed]
            if step == 0:
                banned.append(self.hold)                      # a theme opens with a note
            elif strong:
                sounding = next((t for t in reversed(generated) if t != self.hold), None)
                if sounding is None or sounding < self.first or self.pc[sounding] not in bars[bar]:
                    banned.append(self.hold)                  # the old note does not fit the chord
            return banned
        return ban

    def theme(self, chords: Sequence[Tuple[int, str]], mode: str, style: str,
              steps_per_chord: int, busyness: str, temperature: float = 1.0) -> List[int]:
        """Tokens (one per step) of a melody over these chords, written in C"""
        bars = [chord_pcs(c) for c in chords]
        clash = [clashing_third(c, style) for c in chords]
        ban = self._step_ban(bars, passing_notes(style, mode), clash, steps_per_chord, BUSYNESS[busyness])
        tokens = self.model.generate(
            [self.proc.START_TOKEN, self.proc.pitch_to_token(SEED_PITCH)],
            length=len(chords) * steps_per_chord, temperature=temperature, device=self.device,
            banned_tokens=[self.proc.START_TOKEN, self.proc.END_TOKEN],
            mode=1 if mode == 'minor' else 0, style=STYLES.index('folk'),
            max_runs={self.rest: 4, self.hold: 16}, first_pitch_token=self.first, step_ban=ban)
        return tokens[2:]

    # -- fitting a melody to chords that were varied --------------------------
    def nearest(self, token: int, allowed: Set[int]) -> int:
        """The pitch token closest to `token` whose note is in `allowed`"""
        for distance in range(0, 7):
            for candidate in ((token - distance, token + distance) if distance else (token,)):
                if self.first <= candidate < self.proc.vocab_size and self.pc[candidate] in allowed:
                    return candidate
        return token

    def adapt(self, steps: List[int], chords: Sequence[Tuple[int, str]], mode: str, style: str,
              steps_per_chord: int) -> List[int]:
        """Move any note that does not fit the chords it now sits over"""
        passing = passing_notes(style, mode)
        out = list(steps)
        sounding = None
        for i, token in enumerate(out):
            bar = min(i // steps_per_chord, len(chords) - 1)
            strong = (i % steps_per_chord) % STRONG_EVERY == 0
            pcs = chord_pcs(chords[bar])
            allowed = pcs if strong else (pcs | passing) - {clashing_third(chords[bar], style)}
            if token >= self.first:
                if self.pc[token] not in allowed:
                    token = self.nearest(token, allowed)
                out[i] = sounding = token
            elif token == self.hold:
                if strong and sounding is not None and self.pc[sounding] not in pcs:
                    out[i] = sounding = self.nearest(sounding, pcs)     # a new note on the new chord
            elif token == self.rest:
                sounding = None
        return out

    def end_on_home(self, steps: List[int], root_pc: int, steps_per_chord: int) -> List[int]:
        """The last bar becomes one long home note"""
        out = list(steps)
        start = len(out) - steps_per_chord
        previous = next((t for t in reversed(out[:start]) if t >= self.first), None)
        anchor = previous if previous is not None else self.proc.pitch_to_token(SEED_PITCH)
        out[start] = self.nearest(anchor, {root_pc})
        for i in range(start + 1, len(out)):
            out[i] = self.hold
        return out

    # -- turning steps into notes ----------------------------------------------
    def notes(self, steps: List[int], first_step: int, step_seconds: float, transpose: int,
              steps_per_chord: int) -> List[pretty_midi.Note]:
        out, current = [], None
        for i, token in enumerate(steps):
            start = (first_step + i) * step_seconds
            if token == self.hold:
                if current is not None:
                    current.end = start + step_seconds
            elif token == self.rest:
                current = None
            elif token >= self.first:
                pitch = self.proc.token_to_pitch(token) + transpose
                while pitch > 100:
                    pitch -= 12
                while pitch < 40:
                    pitch += 12
                accent = (i % steps_per_chord) % STRONG_EVERY == 0
                current = pretty_midi.Note(velocity=96 if accent else 84, pitch=int(pitch),
                                           start=start, end=start + step_seconds)
                out.append(current)
        for note in out:                     # a hair of silence so repeated notes are heard
            note.end = max(note.start + step_seconds * 0.5, note.end - step_seconds * 0.12)
        return out


def compose(model, processor, device, sections, chord_size: str, style: str, tonic: int,
            beats_per_chord: int, bpm: float, busyness: str, register: str,
            seed: Optional[int] = None) -> List[pretty_midi.Note]:
    """The melody for a whole progression (a list of chord_form.Built sections)"""
    writer = MelodyWriter(model, processor, device)
    steps_per_chord = beats_per_chord * STEPS_PER_BEAT
    step_seconds = (60.0 / bpm) / STEPS_PER_BEAT
    if seed is not None:
        torch.manual_seed(seed)

    def sized(tokens, mode):
        return [chord_theme.with_chord_size(C.token_chord(t), chord_size, mode, style) for t in tokens]

    written: Dict[tuple, List[int]] = {}
    per_section = []
    for section in sections:
        base = sized(section.base or section.tokens, section.mode)
        key = (section.name, section.mode, tuple(base))
        if key not in written:                      # one melody per theme
            written[key] = writer.theme(base, section.mode, style, steps_per_chord, busyness)
        chords = sized(section.tokens, section.mode)
        per_section.append((writer.adapt(written[key], chords, section.mode, style, steps_per_chord),
                            chords))

    last_steps, last_chords = per_section[-1]
    per_section[-1] = (writer.end_on_home(last_steps, last_chords[-1][0] % 12, steps_per_chord),
                       last_chords)

    notes, first_step = [], 0
    for section, (steps, _) in zip(sections, per_section):
        shift = processor.shift_for_root((tonic + section.offset) % 12) + REGISTER[register]
        notes += writer.notes(steps, first_step, step_seconds, shift, steps_per_chord)
        first_step += len(steps)
    return notes
