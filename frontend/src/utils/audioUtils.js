import * as Tone from 'tone';
import { Midi } from '@tonejs/midi';

// One synth for the lifetime of the page. Notes are scheduled on Tone's
// transport so they can be cancelled; the synth itself is never disposed,
// because release callbacks for notes that are sounding can still fire
// after a stop and would throw "Synth was already disposed".
let synth = null;
let lead = null;      // the melody, when a file has one
let part = null;
let stopTimer = null;

const getSynth = () => {
    if (!synth) {
        synth = new Tone.PolySynth(Tone.Synth, {
            oscillator: { type: 'triangle' },
            envelope: { attack: 0.01, decay: 0.2, sustain: 0.4, release: 0.6 },
        }).toDestination();
    }
    return synth;
};

// A brighter, singing sound for the melody so it stands out from the chords
const getLead = () => {
    if (!lead) {
        lead = new Tone.PolySynth(Tone.Synth, {
            oscillator: { type: 'sine' },
            envelope: { attack: 0.03, decay: 0.15, sustain: 0.7, release: 0.35 },
            volume: -4,
        }).toDestination();
    }
    return lead;
};

export const stopPlayback = () => {
    if (stopTimer) {
        clearTimeout(stopTimer);
        stopTimer = null;
    }
    if (part) {
        part.dispose(); // cancels every note it has not played yet
        part = null;
    }
    Tone.Transport.stop();
    Tone.Transport.cancel();
    if (synth) {
        synth.releaseAll();
    }
    if (lead) {
        lead.releaseAll();
    }
};

// Plays a MIDI Blob. Resolves with the duration in seconds once
// playback has been scheduled; calls onEnd when it finishes.
export const playMidiData = async (midiBlob, onEnd) => {
    // Browsers require the audio context to be started from a user gesture
    await Tone.start();
    stopPlayback();

    const midi = new Midi(await midiBlob.arrayBuffer());
    const events = [];
    midi.tracks.forEach((track) => {
        const isMelody = track.name === 'Melody' || track.instrument.number === 73;
        track.notes.forEach((note) => {
            events.push({
                time: note.time,
                name: note.name,
                duration: note.duration,
                velocity: note.velocity,
                melody: isMelody,
            });
        });
    });

    const chords = getSynth();
    const melody = getLead();
    part = new Tone.Part((time, note) => {
        const instrument = note.melody ? melody : chords;
        instrument.triggerAttackRelease(note.name, note.duration, time, note.velocity);
    }, events).start(0);
    Tone.Transport.start('+0.1');

    const duration = midi.duration;
    stopTimer = setTimeout(() => {
        stopPlayback();
        if (onEnd) onEnd();
    }, (duration + 1) * 1000);

    return duration;
};
