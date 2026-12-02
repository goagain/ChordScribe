# Annotation guide

How ground truth for ChordScribe is made, and the conventions that make labels consistent.
Design rationale lives in `DECISIONS.md` (ADR-017 … ADR-023); this guide is the "how to".

## 1. Workflow

```powershell
# 1. Put your MuseScore export (File → Export → MusicXML) in data/scores/ (gitignored)
# 2a. Synthetic baseline: render the score and label it (perfect alignment)
uv run chordscribe annotate data/scores/song.musicxml --render data/audio/song_synth.wav --check-audio
# 2b. A real recording: align the score's labels to it
uv run chordscribe annotate data/scores/song.musicxml --audio data/audio/song_take1.wav --difficulty solo --check-audio
# 3. Listen to data/audio/<id>.check.wav: clicks on beats (high = downbeat), bass tone on chord roots
# 4. Review the chords the tool lists as low-confidence, fix the score if needed, re-run
```

Each run writes `data/annotations/<id>/`: `chords.lab`, `beats.txt`, `melody.json` + `melody.mid`
(or `melody.local.*`, see §7), and `annotation.json` (everything, typed and versioned).

## 2. Choosing an alignment method

| Recording | Use | Notes |
|---|---|---|
| Rendered from the score | `--render` (method `score`) | Exact for the built-in renderer. `--renderer musescore` estimates and applies MuseScore's constant start delay. |
| Exported from the score yourself (MuseScore MP3/WAV) | `--audio file.mp3 --align score` | Notated tempo + automatically estimated start delay (typically ~70 ms). Quality = share of beats following the notated tempo; < 80% warns (fermatas, rit.) → use `--align dtw`. |
| Played to a metronome | `--align fixed --bpm 96 --offset 1.84` | `--bpm` = what the metronome clicks (the time-signature beat); `--offset` = when bar 1 beat 1 sounds. |
| Steady tempo, no metronome | `--align beats --offset 1.84` | Uses the pipeline's beat tracker; fixes double/half-tempo errors against the score tempo. Give `--offset` if the intro is unclear. |
| Rubato, tempo drift, rit./accel. | `--align dtw` (default with `--audio`) | Synthesizes the score and DTW-aligns it, then snaps beats to a beat tracker (`--refine librosa`, or `madmom` if installed — more precise). Check `alignment.quality` (≥ 0.7 normal; < 0.6 warns) and `beats_snapped` (< 50% warns). |

The recording must match the score's **form**: same repeats, no cuts, same key. If the band skips
a repeat, edit the score (or export a version without that repeat) before aligning. Multi-track
videos: `--audio-stream 1` picks the second audio track.

**Always listen to the check audio.** It's the fastest way to catch a wrong `--offset`, a
one-beat shift, or a section where DTW slipped.

## 3. Parts

* **Melody** = the lead line, labelled at **sounding (concert) pitch**. The alto sax part is
  written a major sixth above sounding; the tool converts it (`toSoundingPitch`) — never transpose
  by hand. Default: the first transposing instrument, else the first part. Override with
  `--melody-part sax` (name substring) or `--melody-part 2` (1-based index).
* **Harmony** = the part chords are inferred from when the score has no chord symbols. Default:
  the first piano/keyboard/guitar part. Override with `--harmony-part`.
* Double stops in the melody part → the top note is the melody. Grace notes are dropped.
  Ties are merged into one note.

## 4. Chord labels

### Source of truth
0. **The recording is the truth, the score is a proxy.** If the score is a fan or simplified
   arrangement (different voicings, a missing intro, a reharmonized bridge), the labels describe
   the score, not necessarily the recording — tag the item `silver`.
1. **Chord symbols in the score win** (`--chords-from auto`, the default). They may be in any part,
   including the sax part at written pitch — they are converted to concert pitch.
2. Without symbols, chords are **inferred** from the harmony part and every chord is marked
   `source: "inferred"` with a confidence. The CLI lists inferred chords with confidence < 0.3:
   review those. If you disagree, the right fix is to **add a chord symbol to the score** at that
   spot (symbols always win) and re-run — never hand-edit `chords.lab`, it is regenerated.

### Granularity
* Label **harmonic rhythm, not every note.** A chord lasts until the harmony changes.
* Default analysis window is one beat (`--chord-window beat`). For music where the piano moves a
  lot within slow harmony (ballads with busy arpeggios), use `--chord-window half_bar`.
* Passing chords shorter than one beat are not labelled; they're absorbed into their neighbours.
* `N` = no chord: rests in the accompaniment, a cappella sections, intros of drums only.

### Vocabulary and syntax
Labels are [Harte syntax](https://ismir2005.ismir.net/proceedings/1080.pdf): `C`, `A:min`, `G:7`,
`F:maj7`, `D:min7`, `B:hdim7`, `B:dim7`, `C:aug`, `D:sus4`, extensions like `C:maj(9)`, inversions
like `C/3`. Explicit symbols keep their full richness (`C:7(b9)`); evaluation reduces labels to the
chosen vocabulary (majmin, sevenths), so detail never hurts.
Inferred chords use: maj, min, 7, maj7, min7, dim, dim7, hdim7, aug, sus2, sus4.

### Inversions
* An inversion is labelled when the chord is **struck with a non-root bass** (`C/3` = C with E in
  the bass). Inferred chords use a *running bass*: the lowest note persists across beats until a
  new bass note is struck, so a boom-chick pattern (bass on 1, chord on 2) is root position.
* A walking or arpeggiated bass under a held chord does **not** change the label: C with a bass
  line C-E-G-A is just `C`.

### Ambiguous cases (and the rule we follow)
| Situation | Rule | Example |
|---|---|---|
| Same notes, different root (6th chords) | **The bass decides** | C-E-G-A over C → `C` (6th not in inferred vocab); over A → `A:min7` |
| Em/C vs Cmaj7 | The bass decides | E-G-B over C → `C:maj7` |
| Suspension resolving within the beat | Label the resolution | Csus4 → C on the same beat → `C` |
| Pedal point under changing chords | Label the upper harmony, bass as inversion only if it's a chord tone | G pedal under C → `C/5` |
| Melody note outside the chord | Ignore it (melody isn't used for inference) | — |
| Arpeggio over a bar | One chord for the bar | C-E-G-C → `C` |
| Single bass note at a change (boom-chick) | Belongs to the chord that follows on the same strong beat | bass G, then B-D-G on beat 2 → `G` from beat 1 |
| Approach tone on a weak beat | Belongs to the current chord | walking A on beat 4 before an F bar → still `C` |
| Truly ambiguous (two equally good readings) | Write a chord symbol in the score | low-confidence chords are listed for exactly this |

## 5. Key and meter
* Key comes from the score's key signature at concert pitch; if MusicXML carries no mode, the tool
  chooses major vs relative minor with music21's key analysis (`key_source: "analyzed"`). Global key
  only; modulations are a Phase 4 analysis concern.
* Beats are metrical beats of the time signature: quarter notes in 4/4, **dotted quarters in 6/8**.
  `beats.txt` positions: 1 = downbeat. Pickup bars get their last positions (a one-beat pickup in
  3/4 is position 3).

## 6. Tags (for slicing eval results)
* `--label-quality gold|silver`: **gold** only if the score is official (or you verified the
  chords by ear) *and* the alignment is exact or you checked it by listening. Fan
  transcriptions, unreviewed inferred chords or unchecked DTW → **silver**. Release gates use
  gold items only (ADR-024).
* `--difficulty`: `synthetic` (rendered from the score) → `solo` (one instrument, real recording)
  → `full_mix` (band / produced track). Rendered items default to `synthetic`, recordings to
  `full_mix`.
* `--genre pop|jazz|classical|…` and repeatable `--tag` for anything else (e.g. `--tag live`).

## 7. Copyright
* Never commit audio/video (`data/audio/` is gitignored) or scores of copyrighted songs
  (`data/scores/` is gitignored).
* `--license copyrighted` (the **default**): chords, beats, key and metadata are committed; the
  melody is written as `melody.local.json` / `melody.local.mid`, which `*.local.*` keeps out of git.
* `--license public-domain` or `--license original`: everything is committed. Use only if true.

## 8. Known limitations
* D.S./D.C./Coda expansion in music21 is partial — the tool warns; check the measure sequence
  with `-v`.
* Alignment is anchored at beats: expressive timing *within* a beat isn't captured, so melody
  onsets carry a few tens of ms of alignment error (measured: ~6 ms median on synthetic rubato,
  ~16 ms median on a MuseScore render). Treat ±50 ms as the floor for note-onset metrics.
* Full-length songs over ~6 minutes make DTW memory-heavy (see ADR-021).
