# 🎵 AI Music Composer

An AI-powered music composition tool that generates chord progressions and melodies using machine learning.

## Features

- 🎼 **Chord progressions** in three styles (classical, indie rock, blues), with a
  repeating theme, three song forms and adjustable variation
- 🎹 Backing chords or arpeggios, three-note or four-note chords, any key, major or minor
- 🎵 A separate **melody** generator (folk and Romantic piano styles)
- 🤖 LSTM-based generation
- 🎹 Real-time MIDI playback and MIDI download
- 🌐 Clean, responsive web interface

## Quick Start

Requires **Python 3.11** (the pinned torch/numpy versions don't support newer
Pythons) and **Node.js**.

### Backend Setup
Run all backend commands from inside `backend/` — paths are relative to it.

```bash
cd backend
py -3.11 -m venv venv           # Windows; use python3.11 on macOS/Linux
venv\Scripts\activate           # Windows; use source venv/bin/activate on macOS/Linux
pip install -r requirements.txt

# Add MIDI files to data/midi_files/ (see Data Setup below)
python train.py                 # Train the model
python -m uvicorn api:app --reload   # Start API server on http://localhost:8000
```

`train.py` options:

| Option | Default | Meaning |
|---|---|---|
| `--epochs` | 15 | epochs to run (with `--resume`: additional epochs) |
| `--seq-length` | 64 | training window length in 1/8-second steps (64 = 8 s) |
| `--stride` | 32 | step between training windows for major folk tunes; smaller = more data, slower |
| `--minor-stride` | 12 | same, for minor folk tunes (rarer, so denser) |
| `--classical-stride` | 64 | same, for major piano pieces (long, so sparser) |
| `--classical-minor-stride` | 32 | same, for minor piano pieces |
| `--batch-size` | 128 | |
| `--lr` | 0.001 | learning rate |
| `--resume` | off | continue from `saved_models/checkpoint.pth` |

The model is saved after every epoch, so you can stop training with Ctrl+C
and still use the latest checkpoint, then pick up later with
`python train.py --resume --epochs 5`. The API loads the model at startup, so
restart it after training.

Check `http://localhost:8000/health` shows `"model_loaded": true`. Interactive
API docs are at `http://localhost:8000/docs`.

### Frontend Setup
In a second terminal:

```bash
cd frontend
npm install
npm start                       # Opens http://localhost:3000
```

The dev server proxies API calls to `http://localhost:8000`.

### Data Setup
Put `.mid`/`.midi` files in `backend/data/midi_files/`, and a `data/keys.json`
giving each tune's key (see below). The model learns a single melody line (the
highest note at each 1/8-second step), so melody-only files work best.

**1. Nottingham folk tunes** (~1000 melodies, 96 of them minor):

```bash
git clone --depth 1 https://github.com/jukedeck/nottingham-dataset.git
mkdir -p backend/data/midi_files
cp nottingham-dataset/MIDI/melody/*.mid backend/data/midi_files/

# Read each tune's true key from the ABC files (writes backend/data/keys.json)
cd backend
python label_keys.py ../nottingham-dataset/ABC_cleaned
```

**2. O'Neill's 1850 Irish tunes** (optional, ~1900 more tunes, ~300 of them
minor). These ship with music21 as ABC text, so they are converted to MIDI
with `abc_to_midi.py`. music21 needs a newer numpy than the training
environment, so use a separate virtual environment for this step:

```bash
cd backend
py -3.11 -m venv abcvenv
abcvenv\Scripts\pip install music21
abcvenv\Scripts\python -c "import music21; print(music21.__path__[0])"   # note this path
abcvenv\Scripts\python abc_to_midi.py "<that path>/corpus/oneills1850/*.abc" --prefix oneills
```

This takes about 15 minutes, adds `oneills_*.mid` files and merges their keys
into `data/keys.json`. It skips tunes in modes other than major/minor
(Dorian, Mixolydian) and a few that fail to parse.

Keys matter: training needs to know whether each tune is major or minor, and
without `data/keys.json` it falls back to key detection, which often mistakes
a major tune for its relative minor (about 10% of tunes). Minor tunes are rare
in folk collections, so more minor MIDI files is the best way to improve the
minor melodies.

**3. Romantic piano from MAESTRO** (for the classical style): recorded
performances of Chopin, Schubert, Liszt, Schumann, Brahms, Rachmaninoff and
others. Download `maestro-v3.0.0-midi.zip` (56 MB) from
https://magenta.tensorflow.org/datasets/maestro, unzip it, then:

```bash
cd backend
python prepare_maestro.py path/to/maestro-v3.0.0
```

This keeps the pieces whose title names a single key ("Ballade No. 1 in G
Minor"), skipping sets like "24 Preludes" that have no single key: about 366
performances, 201 of them minor. It copies them to `data/midi_files/` and adds their
keys, marked as classical, to `data/keys.json`. A piece is labelled with its
home key throughout, so pieces that modulate a lot are labelled noisily.

Piano music needs different melody extraction from folk tunes: notes shorter
than 0.09 s (ornaments, trills) are ignored, and gaps of up to 3 steps
between notes are filled, since pianists lift keys during a legato line.

With all three sets (~3300 pieces, ~87k training windows, about half classical
and half folk, 48% minor), 15 epochs on a CPU takes roughly 2 hours.

**Licences:** MAESTRO is CC BY-NC-SA 4.0 (non-commercial, share-alike; cite
Hawthorne et al., "Enabling Factorized Piano Music Modeling and Generation
with the MAESTRO Dataset", ICLR 2019). The O'Neill's tunes are a public-domain
collection transcribed to ABC by volunteers and distributed with music21's
corpus, which asks that you check each collection's licence before commercial
use. None of the data is committed to this repository.

## Chord progressions

The **Compose** tab writes a chord progression built around a *theme*, so it has
structure rather than wandering, and can add a melody that follows the chords.
The model writes one short theme; everything else is arrangement.

| Control | Options |
|---|---|
| Style | Classical (Romantic piano), Indie rock, Blues |
| Key and mode | any of the 12 keys, major or minor |
| Form | the song structure - see **Structures** below, or build your own |
| Theme | 4-8 chords (12 for blues); how long each section is |
| Repeats | 1-8, for forms that repeat (at most 128 chords in total) |
| Variation | how much each repeat differs from the first (0-100%) |
| Melody | on/off; how busy (sparse, normal, busy); register (low, medium, high) |
| Chords | Triads (3 notes) or Sevenths (4 notes) |
| Pattern | Backing (held chords with a bass note) or Arpeggio |
| Tempo, chord length | 50-140 bpm; one bar or half a bar per chord |
| Creativity | lower = more predictable chords |

**How it works**
1. Every chord is a *degree* of the key (0 = the home chord) plus a type (major,
   minor, diminished, augmented, sus, and dominant/major/minor/half-diminished/
   diminished sevenths), so a pattern is learned once and works in every key.
2. The model (the same LSTM as the melody, told the style, mode, the kind of
   section and its length at every step) writes a theme for each distinct section
   name. Rules keep it a theme: it uses at most 5 different chords (70% of real
   song sections use 4 or fewer) and never repeats a root twice in a row. How it
   opens and closes depends on the section (below).
3. Sections with the same name reuse one theme. Repeats are varied by swapping a
   few chords for close relatives (IV and ii, I and vi, V and V7 ...); the first
   and last chord of a theme stay. The progression finishes on the home chord.
4. Sevenths: chords the model wrote as sevenths stay; triads get the key's usual
   seventh added (dominant seventh on V, major seventh on I and IV, and so on).
5. Chords are voiced with smooth voice leading, a bass note an octave or two
   down, and rendered as MIDI.

**Structures**

| Group | Form | Sections |
|---|---|---|
| Basic | Loop | one theme, repeated |
| | A-B | verse and chorus, repeated |
| | A-A-B-A | the 32-bar song form |
| Songs | Verse - Chorus | repeated |
| | Intro - Verse - Chorus - Verse - Chorus - Outro | the most common real form |
| | ... with a Bridge | Intro, Verse, Chorus, Verse, Chorus, Bridge, Chorus, Outro |
| Blues | 12-bar blues | I7 I7 I7 I7 / IV7 IV7 I7 I7 / V7 IV7 I7 V7, any number of choruses |
| Classical | Binary | A (ends on V), B (ends on the home chord) |
| | Ternary | A, B in a related key, A |
| | Rondo | A, B, A, C, A (B and C in related keys) |
| | Theme and variations | A, then A varied more and more |
| | Period | a "question" ending on V, then an "answer" ending on the home chord |
| Custom | build your own | a list of sections, each with a length and a key |

*Section kinds.* Real songs treat their sections differently: in the indie
data, intros start on the home chord 80% of the time, choruses 41% and bridges
27%, and outros end on it 46% of the time against 30% for verses. The model is
told the kind of section (intro, verse, chorus, bridge, outro, other) while
learning, and sections follow rules by kind: an intro starts at home and ends
on the dominant; a verse starts at home and ends away; a chorus starts anywhere
but where the last section ended; a bridge starts away and ends on the
dominant; the piece closes on the home chord. In a classical form A behaves
like a verse and B, C, D like bridges (contrast, then lead back).

*Key changes.* A section can sit in the same key, the relative major or minor,
the parallel key (same tonic, flipped mode), up a fifth, up a fourth or up a
whole step (the pop "last chorus up a step"). A section in a different mode is
written fresh by the model in that mode; one in the same mode reuses its theme
moved to the new key. The chord list shows the key of every section that
changes it.

*12-bar blues.* The chord data writes a repeated chord once, so chord lengths
are lost and a true 12-bar form cannot be learned from it. It is a fixed
template instead, one chord per bar. Later choruses can get the "quick change"
(IV in bar 2) and a different turnaround, by the Variation setting.

*Custom builder.* Add sections (Intro, Verse, Chorus, Bridge, Outro, or themes
A-F), set each one's length and key, and reorder them. Sections with the same
name reuse one theme; different names get new, contrasting themes. "Edit this
structure" copies any preset into the builder.

**Melody that follows the chords.** The melody is written by the melody model
(it learned how real tunes move, mostly by step with the occasional leap),
steered by the chords while it is written:
- on a strong beat (beats 1 and 3) only notes of the chord that is playing are
  allowed, and a note still ringing may only carry over if it belongs to the
  new chord;
- between strong beats any note of the chord or the key's scale is allowed, as
  a passing note (plus the blues notes in blues, and the leading tone in minor);
- "busyness" sets how often a note may start (every beat, every half beat, every
  quarter beat);
- the piece ends on one long home note.

Like the chords it has structure: a melody is written once per theme, so a
section that returns plays the same melody. If Variation changed a chord of the
returning section, the notes that no longer fit move to the nearest note that
does. Chords and melody have separate random seeds, so **New melody (same
chords)** writes a different melody over the chords you already have. In the
page the melody has its own, brighter sound; in the downloaded MIDI file it is
a separate track (flute). The melody model was trained on folk tunes, so the
melodies are stepwise and singable, with a folk character, whatever the chord
style. This is the one part that is not tuned to the chord style.

**Data and training** (from `backend/`; the data folders can be anywhere)

```bash
# Indie rock and blues: download chordonomicon_v2.csv from
#   https://huggingface.co/datasets/ailsntua/Chordonomicon   (CC BY-NC 4.0)
# Classical: clone these repositories from https://github.com/DCMLab into one
#   folder: chopin_mazurkas liszt_pelerinage schumann_kinderszenen
#   grieg_lyric_pieces tchaikovsky_seasons dvorak_silhouettes medtner_tales
#   debussy_suite_bergamasque beethoven_piano_sonatas   (CC BY-NC-SA 4.0)

python prepare_chords.py --dcml path/to/that/folder --chordonomicon path/to/chordonomicon_v2.csv
python train_chords.py --epochs 20   # about 25 minutes on a CPU
```

Then restart the API. `prepare_chords.py` writes `data/chord_themes.json` (about
168,000 themes: 3,400 classical, 130,000 indie, 32,000 blues) and
`train_chords.py` saves `saved_models/chords_model.pth`. The three styles are
very different in size, so training samples them at fixed shares (25% classical,
40% indie, 35% blues) and keeps the epoch with the best held-out loss.

**Limits**
- Chordonomicon has no key labels, so each song's key is estimated from its
  chords (91% right on tunes with known keys; it can mistake a major key for
  its relative minor). The classical corpus has real keys.
- Chordonomicon writes a repeated chord once, so chord *lengths* are lost. A
  12-bar blues looks like a handful of chord changes, and the app plays each
  chord for a bar by default. Blues themes are blues-flavoured progressions, not
  strict 12-bar forms. The "blues" tag also includes blues rock.
- Chordonomicon is scraped from user-written chord charts on Ultimate Guitar
  (no lyrics or titles are used). Both datasets are non-commercial licences.
- Classical themes are the phrases marked by the annotators (263 pieces, 3,400
  phrases), which is small next to the other two styles.
- Sections longer than 12 chords are cut to their first 8 for training, so
  those themes end where the cut was, not at a natural ending.

## How melodies are represented
Music is cut into 1/8-second steps, and each step keeps only the highest
sounding note. Each step becomes one token: a **pitch** (a note starts),
**HOLD** (the previous note keeps sounding), or **REST**, plus START/END
markers. The LSTM learns to predict the next token; generation samples one
token at a time.

Every training piece is labelled (or detected) as major or minor and shifted so
its tonic is C. The model also receives the tonality (major/minor) and the
**style** (folk or classical) as extra inputs at every step, so it learns each
once and can write any combination.
Generation happens in C and the result is shifted to the chosen **Key**, so
every melody starts on that key's root.

**Mode** picks the tonality and the scale used by **Stay in key**:

| Mode | Scale | Model trained on |
|---|---|---|
| Major | major | major tunes |
| Natural minor | 1 2 ♭3 4 5 ♭6 ♭7 | minor tunes |
| Harmonic minor | 1 2 ♭3 4 5 ♭6 7 | minor tunes |
| Melodic minor | 1 2 ♭3 4 5 6 7 (ascending form) | minor tunes |
| Chromatic | all 12 notes | minor tunes |

The folk tunes use natural minor almost exclusively, so for folk, harmonic and
melodic minor are scale restrictions only: the model hasn't learned how the
raised 6th/7th are normally used. The classical pieces do use them (about
6-7% of notes), so those modes should sound more natural in the classical
style. Unticking **Stay in key** removes the scale restriction (the model
still follows the chosen tonality).

**Style** picks folk tunes or Romantic piano. Classical melodies start on the
key's root an octave higher, and, being the top line of piano music, cover a
wide range.