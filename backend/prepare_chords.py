"""Turn chord datasets into training "themes" for the chord model.

A theme is a short chord sequence (4-12 chords) written relative to its key's
tonic, with its style and mode (major or minor). Two sources:

  * Chordonomicon (indie rock and blues): chord charts of ~680,000 songs with
    verse/chorus/bridge tags. Needs the CSV from
    https://huggingface.co/datasets/ailsntua/Chordonomicon (CC BY-NC 4.0).
    It has no key labels, so each song's key is estimated from its chords.
    A song is "blues" if its Spotify genre tags mention blues, else "indie" if
    they mention indie. Each distinct section of a song becomes a theme.
  * DCML Romantic Piano Corpus (classical): chords labelled by music scholars,
    with the key of every chord, so no estimation is needed. Each phrase
    (between the phrase marks) becomes a theme. Clone the corpora from
    https://github.com/DCMLab (chopin_mazurkas, liszt_pelerinage, ...) into
    one folder. CC BY-NC-SA 4.0.

    python prepare_chords.py --chordonomicon path/to/chordonomicon_v2.csv \
        --dcml path/to/folder_with_the_corpora

Writes data/chord_themes.json (git-ignored).
"""
import argparse
import collections
import csv
import glob
import json
import os
import random
import re
import sys

import chords as C

MIN_LEN, MAX_LEN = 4, 12   # theme lengths the app offers (4-8, and 12 for blues)
CHUNK = 8                  # a longer section contributes its first CHUNK chords
STYLES = ['classical', 'indie', 'blues']

TAG = re.compile(r'^<([a-z]+)_?\d*>$')

# DCML chord_type -> our quality. Augmented-sixth chords (It, Fr, Ger) are
# dominant-type chords, so they become dominant sevenths.
DCML_QUALITY = {
    'M': 'maj', 'm': 'min', 'o': 'dim', '+': 'aug',
    'Mm7': 'dom7', 'MM7': 'maj7', 'mm7': 'min7', '%7': 'hdim7', 'o7': 'dim7',
    'mM7': 'min', '+7': 'aug', '+M7': 'aug', 'It': 'dom7', 'Fr': 'dom7', 'Ger': 'dom7',
}


def themes_from(sequence, style, mode, part):
    """Cut a chord sequence (collapsed, relative to the tonic) into themes"""
    if len(sequence) < MIN_LEN:
        return []
    if len(sequence) > MAX_LEN:
        sequence = sequence[:CHUNK]
    return [{'style': style, 'mode': mode, 'part': part,
             'chords': [C.chord_token(d, q) for d, q in sequence]}]


def collapse(seq):
    return [c for i, c in enumerate(seq) if i == 0 or c != seq[i - 1]]


def chordonomicon(path, limit_per_style):
    csv.field_size_limit(10 ** 9)
    out, songs = [], collections.Counter()
    with open(path, encoding='utf-8', newline='') as f:
        for row in csv.DictReader(f):
            genres = (row['genres'] or '').lower()
            style = 'blues' if 'blues' in genres else 'indie' if 'indie' in genres else None
            if style is None or songs[style] >= limit_per_style:
                continue

            parts, current, name = [], [], 'song'
            for token in row['chords'].split():
                m = TAG.match(token)
                if m:
                    if current:
                        parts.append((name, current))
                    name, current = m.group(1), []
                else:
                    parsed = C.parse_chordonomicon(token)
                    if parsed is None:
                        current = None
                        break
                    current.append(parsed)
            if current is None:
                continue
            if current:
                parts.append((name, current))
            whole = collapse([c for _, p in parts for c in p])
            if len(whole) < MIN_LEN:
                continue

            tonic, mode = C.estimate_key(whole)
            songs[style] += 1
            seen = set()
            for name, part in parts:
                relative = collapse(C.to_relative(part, tonic, mode))
                key = tuple(relative)
                if key in seen:           # verse 2 usually repeats verse 1
                    continue
                seen.add(key)
                out += themes_from(relative, style, mode, name)
    print(f"Chordonomicon: {dict(songs)} songs -> {len(out)} themes")
    return out


def dcml(folder):
    out, pieces = [], 0
    for path in sorted(glob.glob(os.path.join(folder, '*', 'harmonies', '*.tsv'))):
        with open(path, encoding='utf-8') as f:
            rows = list(csv.DictReader(f, delimiter='\t'))
        pieces += 1

        run, run_key, last = [], None, None

        def flush():
            nonlocal run
            if run_key is not None:
                out.extend(themes_from(run, 'classical', run_key, 'phrase'))
            run = []

        for r in rows:
            if '{' in r['phraseend']:
                flush()
                last = None
            if not r['chord_type']:
                continue
            quality = DCML_QUALITY.get(r['chord_type'])
            if quality is None or r['root'] == '':
                continue
            mode = 'minor' if r['localkey_is_minor'] == '1' else 'major'
            if mode != run_key:           # key change: start a new theme
                flush()
                run_key, last = mode, None
            chord = ((7 * int(r['root'])) % 12, quality)   # root counted in fifths
            if chord != last:
                run.append(chord)
            last = chord
            if '}' in r['phraseend']:
                flush()
                last = None
        flush()
    print(f"DCML: {pieces} pieces -> {sum(t['style'] == 'classical' for t in out)} themes")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--chordonomicon')
    parser.add_argument('--dcml')
    parser.add_argument('--songs-per-style', type=int, default=30000,
                        help="cap on songs read per style, to keep training quick")
    parser.add_argument('--out', default='data/chord_themes.json')
    args = parser.parse_args()
    if not (args.chordonomicon or args.dcml):
        parser.error("give --chordonomicon and/or --dcml")

    themes = []
    if args.dcml:
        themes += dcml(args.dcml)
    if args.chordonomicon:
        themes += chordonomicon(args.chordonomicon, args.songs_per_style)

    random.Random(0).shuffle(themes)
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    with open(args.out, 'w', encoding='utf-8') as f:
        json.dump(themes, f, separators=(',', ':'))

    print(f"\n{len(themes)} themes written to {args.out}")
    by = collections.Counter((t['style'], t['mode']) for t in themes)
    for style in STYLES:
        print(f"  {style:9} major {by[(style, 'major')]:7}  minor {by[(style, 'minor')]:7}")
    lengths = collections.Counter(len(t['chords']) for t in themes)
    print("  theme lengths:", dict(sorted(lengths.items())))
    quality = collections.Counter(C.token_chord(c)[1] for t in themes for c in t['chords'])
    total = sum(quality.values())
    print("  chord types:", [(q, f"{n / total:.1%}") for q, n in quality.most_common()])


if __name__ == '__main__':
    main()
