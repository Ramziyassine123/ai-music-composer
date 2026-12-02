import React, { useState } from 'react';
import ChordGenerator from './components/ChordGenerator';
import MusicGenerator from './components/MusicGenerator';
import './styles/App.css';

function App() {
    // Composing (chords plus a melody that follows them) is the main page. The
    // older stand-alone melody generator stays on its own tab for now.
    const [tab, setTab] = useState('chords');

    return (
        <div className="App">
            <header className="App-header">
                <h1>🎵 AI Music Composer</h1>
                <p>Compose chord progressions with a structure, and a melody that follows them</p>
                <div className="tabs">
                    <button className={tab === 'chords' ? 'tab active' : 'tab'}
                            onClick={() => setTab('chords')}>Compose</button>
                    <button className={tab === 'melody' ? 'tab active' : 'tab'}
                            onClick={() => setTab('melody')}>Melody only</button>
                </div>
            </header>

            <main className="App-main">
                {tab === 'chords' ? <ChordGenerator /> : <MusicGenerator />}
            </main>

            <footer className="App-footer">
                <p>Built with React, PyTorch, and ❤️</p>
            </footer>
        </div>
    );
}

export default App;
