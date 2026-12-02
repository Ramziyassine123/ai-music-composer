"""POST /generate_chords: a chord progression with a theme, a structure and variation.

  1. The structure is a list of sections (a preset such as verse-chorus-bridge,
     a classical form, the 12-bar blues, or a custom list from the builder).
     Sections with the same name share one theme.
  2. The model writes each distinct theme in the style and mode asked for, as
     the kind of section it is (intro, verse, chorus ...). All chords are
     relative to the tonic of the section's key, so any key works, and a
     section can sit in a different key (chord_form.py).
  3. Repeats are varied, the piece closes on the home chord, and chords become
     three- or four-note chords played as backing chords or arpeggios
     (chord_render.py).

The reply is a MIDI file; the chord names come back in the X-Chord-Progression
header so the page can show them. GET /chord_forms lists the structures.
The chord model is loaded once at startup.
"""
import io
import json
import os
import random
from typing import List, Literal, Optional

import torch
from fastapi import APIRouter, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, Field, field_validator

import chord_form
import chord_melody
import chord_render
import chord_theme
import chords as C
from model import MusicLSTM
from midi_utils import MidiProcessor

router = APIRouter()

MODEL_PATH = 'saved_models/chords_model.pth'
META_PATH = 'saved_models/chords_meta.json'

chord_model = None
chord_meta = None
# The melody model (loaded by api.py) writes the melody that follows the chords
melody_model = None
melody_processor = None


def set_melody(model, processor) -> None:
    global melody_model, melody_processor
    melody_model, melody_processor = model, processor


def load_chord_model(device) -> None:
    """Load the trained chord model if there is one (called at API startup)"""
    global chord_model, chord_meta
    chord_model, chord_meta = None, None
    if not (os.path.exists(MODEL_PATH) and os.path.exists(META_PATH)):
        print("Chord model not found. Train it with: python train_chords.py")
        return
    try:
        with open(META_PATH, encoding='utf-8') as f:
            meta = json.load(f)
        if meta.get('format') != C.CHORD_FORMAT or meta.get('vocab_size') != C.VOCAB_SIZE:
            print("Saved chord model is in an old format. Retrain: python train_chords.py")
            return
        model = MusicLSTM(meta['vocab_size'], **meta['model_args'])
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        model.to(device).eval()
        chord_model, chord_meta = model, meta
        print("Chord model loaded successfully!")
    except Exception as e:
        print(f"Failed to load chord model ({e}). Retrain: python train_chords.py")


def _check_length(value: int) -> int:
    # 4-8 chords for any style; 12 is the length of a blues
    if not 4 <= value <= 12 or 9 <= value <= 11:
        raise ValueError("a theme has 4-8 chords, or 12")
    return value


class SectionIn(BaseModel):
    """One block of the custom builder"""
    name: Literal['intro', 'verse', 'chorus', 'bridge', 'outro', 'A', 'B', 'C', 'D', 'E', 'F']
    length: int = 4
    key: Literal['same', 'relative', 'parallel', 'dominant', 'subdominant', 'up_step'] = 'same'

    @field_validator('length')
    @classmethod
    def _length(cls, value):
        return _check_length(value)


class ChordRequest(BaseModel):
    style: Literal['classical', 'indie', 'blues'] = 'classical'
    key: str = 'A'
    mode: Literal['major', 'minor'] = 'minor'
    # Chords in a theme (a preset uses this for its sections)
    theme_length: int = 4
    form: Literal['loop', 'ab', 'aaba', 'verse_chorus', 'song', 'song_bridge', 'blues12',
                  'binary', 'ternary', 'rondo', 'variations', 'period', 'custom'] = 'loop'
    sections: Optional[List[SectionIn]] = Field(None, max_length=32)   # for form='custom'
    repeats: int = Field(2, ge=1, le=8)         # for forms that repeat (see /chord_forms)
    variation: float = Field(0.3, ge=0, le=1)   # how much repeats differ
    chord_size: Literal['triads', 'sevenths'] = 'triads'
    pattern: Literal['backing', 'arpeggio'] = 'backing'
    bpm: int = Field(90, ge=40, le=180)
    beats_per_chord: Literal[2, 4] = 4
    temperature: float = Field(0.9, gt=0, le=2)  # lower = more predictable chords
    seed: Optional[int] = None                   # same seed, same progression
    # A melody that follows the chords (chord_melody.py)
    melody: bool = False
    melody_busyness: Literal['sparse', 'normal', 'busy'] = 'normal'
    melody_register: Literal['low', 'mid', 'high'] = 'mid'
    melody_seed: Optional[int] = None            # change it for a new melody over the same chords

    @field_validator('theme_length')
    @classmethod
    def _theme_length(cls, value):
        return _check_length(value)


@router.get("/chord_forms")
async def chord_forms():
    """The structures the page offers: id, label, group, and whether 'repeats' applies"""
    return [{'id': form_id, 'label': label, 'group': group, 'repeats': repeats}
            for form_id, (label, group, repeats) in chord_form.PRESETS.items()]


@router.get("/chord_forms/{form_id}")
async def chord_form_outline(form_id: str, theme_length: int = 4,
                             mode: Literal['major', 'minor'] = 'minor', repeats: int = 2):
    """The sections a structure would have for these settings, and the total
    number of chords, so the page can show an outline before generating and
    copy a preset into the custom builder."""
    if form_id not in chord_form.PRESETS or form_id == 'custom':
        raise HTTPException(status_code=404, detail=f"Unknown form: {form_id}")
    try:
        _check_length(theme_length)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    repeats = max(1, min(repeats, 8))
    if form_id == 'blues12':
        sections = [{'name': '12-bar blues', 'length': 12, 'key': 'same'}] * repeats
    else:
        used = repeats if chord_form.PRESETS[form_id][2] else 1
        sections = [{'name': s.name, 'length': s.length, 'key': s.key}
                    for s in chord_form.preset(form_id, theme_length, mode, used)]
    return {'sections': sections, 'total': sum(s['length'] for s in sections)}


def _key_name(tonic: int, mode: str, flats: Optional[bool] = None) -> str:
    if flats is None:
        flats = C.prefer_flats(tonic, mode)
    names = C.FLAT_NAMES if flats else C.NOTE_NAMES
    return f"{names[tonic % 12]} {mode}"


@router.post("/generate_chords")
async def generate_chords(request: ChordRequest):
    try:
        tonic = MidiProcessor.key_root(request.key)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))

    uses_model = request.form != 'blues12'
    if uses_model and chord_model is None:
        raise HTTPException(status_code=503,
                            detail="Chord model not loaded. Train it: python train_chords.py")
    if request.melody and melody_model is None:
        raise HTTPException(status_code=503,
                            detail="Melody model not loaded. Train it: python train.py")

    try:
        if request.form == 'custom':
            if not request.sections:
                raise HTTPException(status_code=422, detail="Add at least one section.")
            specs = [chord_form.SectionSpec(s.name, s.length, s.key) for s in request.sections]
            total = sum(s.length for s in specs)
        elif request.form == 'blues12':
            specs, total = None, 12 * request.repeats
        else:
            repeats = request.repeats if chord_form.PRESETS[request.form][2] else 1
            specs = chord_form.preset(request.form, request.theme_length, request.mode, repeats)
            total = sum(s.length for s in specs)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    if total > chord_form.MAX_TOTAL_CHORDS:
        raise HTTPException(
            status_code=422,
            detail=f"At most {chord_form.MAX_TOTAL_CHORDS} chords in total (this makes {total}); "
                   f"use fewer repeats or shorter sections.")

    try:
        if specs is None:
            rng = random.Random(request.seed)
            sections = chord_form.blues12(request.mode, request.repeats, request.variation, rng)
        else:
            device = next(chord_model.parameters()).device
            sections = chord_form.build_progression(
                chord_model, device, request.style, request.mode, specs, request.variation,
                request.temperature, chord_meta['styles'], chord_meta['modes'], request.seed)

        # Spell the chords the way the key was picked: F# and C# give sharps,
        # Eb, Ab and Bb give flats; the plain keys follow the usual convention
        spelling = ('b' in request.key.strip()[1:]) if request.key.strip()[1:2] in ('b', '#') else None
        progression, labels = [], []
        for section in sections:
            section_tonic = (tonic + section.offset) % 12
            names = []
            for token in section.tokens:
                degree, quality = chord_theme.with_chord_size(
                    C.token_chord(token), request.chord_size, section.mode, request.style)
                progression.append(((section_tonic + degree) % 12, quality))
                names.append(C.chord_label(section_tonic, degree, quality, section.mode, spelling))
            label = section.label
            if section.offset or section.mode != request.mode:
                label += f" [{_key_name(section_tonic, section.mode, spelling)}]"
            labels.append(f"{label}: " + ' '.join(names))

        melody = None
        if request.melody:
            melody = chord_melody.compose(
                melody_model, melody_processor, next(melody_model.parameters()).device, sections,
                request.chord_size, request.style, tonic, request.beats_per_chord, request.bpm,
                request.melody_busyness, request.melody_register, request.melody_seed)

        midi = chord_render.render(progression, request.pattern, request.bpm,
                                   request.beats_per_chord, melody)
        data = io.BytesIO()
        midi.write(data)
        return Response(
            content=data.getvalue(), media_type="audio/midi",
            headers={"Content-Disposition": "attachment; filename=chords.mid",
                     "X-Chord-Progression": ' | '.join(labels)})
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Chord generation failed: {e}")
