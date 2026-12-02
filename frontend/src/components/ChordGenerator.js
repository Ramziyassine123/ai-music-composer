// The composer: chords with a structure, and a melody that follows them.
//
// The backend writes one theme per section name (4-12 chords each) in the chosen
// style, lays the sections out as a structure (a preset such as verse-chorus-
// bridge, a classical form, the 12-bar blues, or a custom list built here),
// repeats them with optional variation and plays the chords as backing chords
// or arpeggios. If asked, it also writes a melody over the chords (strong beats
// on chord notes, one melody per theme). The reply is a MIDI file plus the
// chord names (in the X-Chord-Progression header), shown below the controls.
// Chords and melody have their own random seeds, so "New melody" can write a
// different melody over the chords you already have.
import React, { useEffect, useState } from 'react';
import axios from 'axios';
import { playMidiData, stopPlayback } from '../utils/audioUtils';

const KEYS = ['C', 'C#', 'D', 'Eb', 'E', 'F', 'F#', 'G', 'Ab', 'A', 'Bb', 'B'];
const MAX_TOTAL_CHORDS = 128;                    // same limit as the backend

// Used if the backend's list of structures can't be fetched
const FALLBACK_FORMS = [
    { id: 'loop', label: 'Loop (one theme repeated)', group: 'any', repeats: true },
    { id: 'ab', label: 'A-B (verse, chorus)', group: 'any', repeats: true },
    { id: 'aaba', label: 'A-A-B-A (32-bar song form)', group: 'any', repeats: true },
    { id: 'custom', label: 'Custom', group: 'any', repeats: false },
];
const GROUP_LABELS = { any: 'Basic', song: 'Songs', blues: 'Blues', classical: 'Classical' };
const DEFAULT_FORM = { classical: 'ternary', indie: 'song', blues: 'blues12' };

const SECTION_NAMES = [
    ['intro', 'Intro'], ['verse', 'Verse'], ['chorus', 'Chorus'], ['bridge', 'Bridge'],
    ['outro', 'Outro'], ['A', 'A'], ['B', 'B'], ['C', 'C'], ['D', 'D'],
];
const KEY_CHANGES = [
    ['same', 'Same key'], ['relative', 'Relative major/minor'], ['parallel', 'Parallel (flip major/minor)'],
    ['dominant', 'Up a fifth'], ['subdominant', 'Up a fourth'], ['up_step', 'Up a whole step'],
];

const ChordGenerator = () => {
    const [settings, setSettings] = useState({
        style: 'classical',
        key: 'A',
        mode: 'minor',
        theme_length: 4,
        form: 'ternary',
        repeats: 2,
        variation: 0.3,
        chord_size: 'triads',
        pattern: 'backing',
        bpm: 90,
        beats_per_chord: 4,
        temperature: 0.9,
        melody: true,
        melody_busyness: 'normal',
        melody_register: 'mid',
    });
    // Random seeds of the last result, to keep the chords and change only the melody
    const [seeds, setSeeds] = useState(null);
    // The custom builder's sections
    const [sections, setSections] = useState([
        { name: 'verse', length: 4, key: 'same' }, { name: 'chorus', length: 4, key: 'same' },
        { name: 'verse', length: 4, key: 'same' }, { name: 'chorus', length: 4, key: 'same' },
    ]);
    const [forms, setForms] = useState(FALLBACK_FORMS);
    const [outline, setOutline] = useState(null);     // {sections, total} of the chosen preset
    const [isGenerating, setIsGenerating] = useState(false);
    const [midi, setMidi] = useState(null);
    const [result, setResult] = useState([]);         // [{name, chords}] of the last result
    const [isPlaying, setIsPlaying] = useState(false);

    // Stop any playing audio when the tab is left
    useEffect(() => stopPlayback, []);

    // The structures the backend offers
    useEffect(() => {
        axios.get('/chord_forms').then((r) => setForms(r.data)).catch(() => setForms(FALLBACK_FORMS));
    }, []);

    const set = (field, value) => setSettings((s) => ({ ...s, [field]: value }));
    const formInfo = forms.find((f) => f.id === settings.form) || FALLBACK_FORMS[0];
    const isCustom = settings.form === 'custom';
    const isBlues12 = settings.form === 'blues12';

    // The outline of a preset (its sections and total chords) for the settings chosen
    useEffect(() => {
        if (isCustom) { setOutline(null); return; }
        let cancelled = false;
        axios.get(`/chord_forms/${settings.form}`, {
            params: { theme_length: settings.theme_length, mode: settings.mode, repeats: settings.repeats },
        }).then((r) => { if (!cancelled) setOutline(r.data); })
            .catch(() => { if (!cancelled) setOutline(null); });
        return () => { cancelled = true; };
    }, [settings.form, settings.theme_length, settings.mode, settings.repeats, isCustom]);

    // 12-chord themes are offered for blues only
    const lengths = settings.style === 'blues' ? [4, 5, 6, 7, 8, 12] : [4, 5, 6, 7, 8];
    const total = isCustom ? sections.reduce((n, s) => n + s.length, 0) : (outline ? outline.total : 0);
    const tooLong = total > MAX_TOTAL_CHORDS;
    const emptyCustom = isCustom && sections.length === 0;

    const changeStyle = (style) => {
        setSettings((s) => ({
            ...s,
            style,
            form: DEFAULT_FORM[style],
            theme_length: style !== 'blues' && s.theme_length === 12 ? 8 : s.theme_length,
        }));
    };

    // --- the custom builder ---
    const editSection = (i, field, value) =>
        setSections((list) => list.map((s, j) => (j === i ? { ...s, [field]: value } : s)));
    const moveSection = (i, delta) =>
        setSections((list) => {
            const j = i + delta;
            if (j < 0 || j >= list.length) return list;
            const copy = [...list];
            [copy[i], copy[j]] = [copy[j], copy[i]];
            return copy;
        });
    const removeSection = (i) => setSections((list) => list.filter((_, j) => j !== i));
    const addSection = () => setSections((list) => [...list, { name: 'verse', length: 4, key: 'same' }]);
    // Copy the chosen preset into the builder so it can be edited
    const editThisStructure = () => {
        if (!outline) return;
        const unnamed = outline.sections.some((s) => !SECTION_NAMES.some(([id]) => id === s.name));
        if (unnamed) {
            alert('The 12-bar blues is a fixed template and cannot be edited as sections.');
            return;
        }
        setSections(outline.sections.map((s) => ({ ...s })));
        set('form', 'custom');
    };

    const randomSeed = () => Math.floor(Math.random() * 2147483647);

    // melodyOnly: keep the chords of the last result and write a new melody
    const generate = async (melodyOnly = false) => {
        setIsGenerating(true);
        stopPlayback();
        setIsPlaying(false);
        try {
            const next = melodyOnly && seeds
                ? { seed: seeds.seed, melody_seed: randomSeed() }
                : { seed: randomSeed(), melody_seed: randomSeed() };
            setSeeds(next);
            const body = { ...settings, ...next };
            if (isCustom) body.sections = sections;
            const response = await axios.post('/generate_chords', body, { responseType: 'blob' });
            setMidi(response.data);
            const text = response.headers['x-chord-progression'] || '';
            setResult(text.split(' | ').filter(Boolean).map((part) => {
                const at = part.indexOf(': ');
                return { name: part.slice(0, at), chords: part.slice(at + 2).split(' ') };
            }));
        } catch (error) {
            console.error('Chord generation failed:', error);
            let detail = 'Make sure the backend is running!';
            // The error body is a Blob because of responseType: 'blob'
            if (error.response && error.response.data instanceof Blob) {
                try {
                    const data = JSON.parse(await error.response.data.text());
                    detail = Array.isArray(data.detail)
                        ? data.detail.map((d) => d.msg).join('; ')
                        : data.detail || detail;
                } catch (e) { /* not JSON */ }
            }
            alert(`Failed to generate chords: ${detail}`);
        } finally {
            setIsGenerating(false);
        }
    };

    const play = async () => {
        if (isPlaying) {
            stopPlayback();
            setIsPlaying(false);
            return;
        }
        if (midi) {
            try {
                setIsPlaying(true);
                await playMidiData(midi, () => setIsPlaying(false));
            } catch (error) {
                console.error('Playback failed:', error);
                setIsPlaying(false);
                alert('Playback failed. Please try again.');
            }
        }
    };

    const download = () => {
        if (!midi) return;
        const url = URL.createObjectURL(midi);
        const a = document.createElement('a');
        a.href = url;
        a.download = 'composition.mid';
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
        URL.revokeObjectURL(url);
    };

    const outlineText = outline
        ? outline.sections.map((s) => `${s.name} ${s.length}${s.key !== 'same' ? ` (${s.key})` : ''}`).join(' · ')
        : '';
    const groups = ['any', 'song', 'blues', 'classical'];

    return (
        <div className="music-generator">
            <div className="controls">
                <h4 className="group-title">Style and key</h4>
                <div className="control-group">
                    <label>Style:</label>
                    <select value={settings.style} onChange={(e) => changeStyle(e.target.value)}>
                        <option value="classical">Classical (Romantic piano)</option>
                        <option value="indie">Indie rock</option>
                        <option value="blues">Blues</option>
                    </select>
                </div>

                <div className="control-group">
                    <label>Key:</label>
                    <select value={settings.key} onChange={(e) => set('key', e.target.value)}>
                        {KEYS.map((k) => <option key={k} value={k}>{k}</option>)}
                    </select>
                    <select value={settings.mode} onChange={(e) => set('mode', e.target.value)}>
                        <option value="major">Major</option>
                        <option value="minor">Minor</option>
                    </select>
                </div>

                <h4 className="group-title">Structure</h4>
                <div className="control-group">
                    <label>Form:</label>
                    <select value={settings.form} onChange={(e) => set('form', e.target.value)}>
                        {groups.map((g) => (
                            <optgroup key={g} label={GROUP_LABELS[g]}>
                                {forms.filter((f) => f.group === g && f.id !== 'custom').map((f) => (
                                    <option key={f.id} value={f.id}>{f.label}</option>
                                ))}
                            </optgroup>
                        ))}
                        <option value="custom">Custom (build your own)</option>
                    </select>
                </div>

                {!isCustom && !isBlues12 && (
                    <div className="control-group">
                        <label>Theme:</label>
                        <select value={settings.theme_length}
                                onChange={(e) => set('theme_length', parseInt(e.target.value, 10))}>
                            {lengths.map((n) => <option key={n} value={n}>{n} chords</option>)}
                        </select>
                    </div>
                )}

                {!isCustom && formInfo.repeats && (
                    <div className="control-group">
                        <label>{isBlues12 ? 'Choruses:' : 'Repeats:'}</label>
                        <input type="range" min="1" max="8" value={settings.repeats}
                               onChange={(e) => set('repeats', parseInt(e.target.value, 10))} />
                        <span>{settings.repeats}x</span>
                    </div>
                )}

                {!isCustom && outline && (
                    <div className="outline">
                        <div>{outlineText}</div>
                        <button className="link-btn" onClick={editThisStructure}>Edit this structure</button>
                    </div>
                )}

                {isCustom && (
                    <div className="builder">
                        {sections.map((s, i) => (
                            <div key={i} className="builder-row">
                                <span className="builder-number">{i + 1}</span>
                                <select value={s.name} onChange={(e) => editSection(i, 'name', e.target.value)}>
                                    {SECTION_NAMES.map(([id, label]) => <option key={id} value={id}>{label}</option>)}
                                </select>
                                <select value={s.length}
                                        onChange={(e) => editSection(i, 'length', parseInt(e.target.value, 10))}>
                                    {lengths.map((n) => <option key={n} value={n}>{n} chords</option>)}
                                </select>
                                <select value={s.key} onChange={(e) => editSection(i, 'key', e.target.value)}>
                                    {KEY_CHANGES.map(([id, label]) => <option key={id} value={id}>{label}</option>)}
                                </select>
                                <button className="icon-btn" title="Move up" onClick={() => moveSection(i, -1)}>↑</button>
                                <button className="icon-btn" title="Move down" onClick={() => moveSection(i, 1)}>↓</button>
                                <button className="icon-btn" title="Remove" onClick={() => removeSection(i)}>✕</button>
                            </div>
                        ))}
                        <button className="link-btn" onClick={addSection}>+ Add section</button>
                        <div className="hint">
                            Sections with the same name reuse one theme (varied on repeats); different
                            names get new contrasting themes.
                        </div>
                    </div>
                )}

                <div className="control-group">
                    <label>Variation:</label>
                    <input type="range" min="0" max="1" step="0.1" value={settings.variation}
                           onChange={(e) => set('variation', parseFloat(e.target.value))} />
                    <span>{Math.round(settings.variation * 100)}%</span>
                </div>

                <h4 className="group-title">Melody</h4>
                <div className="control-group">
                    <label className="checkbox-label">
                        <input type="checkbox" checked={settings.melody}
                               onChange={(e) => set('melody', e.target.checked)} />
                        Add a melody that follows the chords
                    </label>
                </div>
                {settings.melody && (
                    <div className="control-group">
                        <label>Melody:</label>
                        <select value={settings.melody_busyness}
                                onChange={(e) => set('melody_busyness', e.target.value)}>
                            <option value="sparse">Sparse (a note every beat)</option>
                            <option value="normal">Normal</option>
                            <option value="busy">Busy</option>
                        </select>
                        <select value={settings.melody_register}
                                onChange={(e) => set('melody_register', e.target.value)}>
                            <option value="low">Low</option>
                            <option value="mid">Medium</option>
                            <option value="high">High</option>
                        </select>
                    </div>
                )}

                <h4 className="group-title">Chords and sound</h4>
                <div className="control-group">
                    <label>Chords:</label>
                    <select value={settings.chord_size} onChange={(e) => set('chord_size', e.target.value)}>
                        <option value="triads">Triads (3 notes)</option>
                        <option value="sevenths">Sevenths (4 notes)</option>
                    </select>
                    <select value={settings.pattern} onChange={(e) => set('pattern', e.target.value)}>
                        <option value="backing">Backing</option>
                        <option value="arpeggio">Arpeggio</option>
                    </select>
                </div>

                <div className="control-group">
                    <label>Tempo:</label>
                    <input type="range" min="50" max="140" step="5" value={settings.bpm}
                           onChange={(e) => set('bpm', parseInt(e.target.value, 10))} />
                    <span>{settings.bpm} bpm</span>
                </div>

                <div className="control-group">
                    <label>Each chord:</label>
                    <select value={settings.beats_per_chord}
                            onChange={(e) => set('beats_per_chord', parseInt(e.target.value, 10))}>
                        <option value={4}>1 bar (4 beats)</option>
                        <option value={2}>half a bar (2 beats)</option>
                    </select>
                </div>

                <div className="control-group">
                    <label>Creativity:</label>
                    <input type="range" min="0.5" max="1.5" step="0.1" value={settings.temperature}
                           onChange={(e) => set('temperature', parseFloat(e.target.value))} />
                    <span>{settings.temperature.toFixed(1)}</span>
                </div>

                <div className="hint">
                    {total} chords in total{tooLong ? ` - too many (at most ${MAX_TOTAL_CHORDS})` : ''}
                </div>

                <button onClick={() => generate(false)} disabled={isGenerating || tooLong || emptyCustom}
                        className="generate-btn">
                    {isGenerating ? 'Generating...' : 'Generate'}
                </button>
            </div>

            {midi && (
                <div className="music-controls">
                    <h3>{settings.melody ? 'Chords and melody' : 'Chord progression'}</h3>
                    <div className="chord-sections">
                        {result.map((section, i) => (
                            <div key={i} className="chord-section">
                                <span className="section-name">{section.name}</span>
                                {section.chords.map((chord, j) => (
                                    <span key={j} className="chord-chip">{chord}</span>
                                ))}
                            </div>
                        ))}
                    </div>
                    {seeds && (
                        <div className="hint">
                            Seeds (to reproduce this result): chords {seeds.seed}, melody {seeds.melody_seed}
                        </div>
                    )}
                    <div className="playback-controls">
                        <button onClick={play} className="play-btn">
                            {isPlaying ? 'Stop' : 'Play'}
                        </button>
                        {settings.melody && (
                            <button onClick={() => generate(true)} disabled={isGenerating}
                                    className="download-btn">
                                New melody (same chords)
                            </button>
                        )}
                        <button onClick={download} className="download-btn">
                            Download MIDI
                        </button>
                    </div>
                </div>
            )}
        </div>
    );
};

export default ChordGenerator;
