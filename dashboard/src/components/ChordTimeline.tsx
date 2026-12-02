import { useEffect, useRef, useState } from "react";
import type { Segment } from "../api";
import { chordColor, displayLabel, formatTime, mismatches } from "../lib/timeline";

export interface Lane { name: string; segments: Segment[] }

interface Props {
  lanes: Lane[];
  duration: number;
  beats?: number[];
  reference?: Segment[];            // when set, mismatching spans of other lanes get a red bar
  audio?: HTMLAudioElement | null;  // playhead + click-to-seek
  pxPerSecond?: number;
}

const LANE_H = 34;
const LABEL_W = 120;

/** Horizontal chord lanes on a shared time axis, with a playhead that follows the audio. */
export function ChordTimeline({ lanes, duration, beats = [], reference, audio,
                                pxPerSecond = 40 }: Props) {
  const [time, setTime] = useState(0);
  const scroller = useRef<HTMLDivElement>(null);
  const width = Math.max(1, duration * pxPerSecond);

  useEffect(() => {
    if (!audio) return;
    let frame = 0;
    const tick = () => { setTime(audio.currentTime); frame = requestAnimationFrame(tick); };
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [audio]);

  useEffect(() => {                  // keep the playhead in view while playing
    const el = scroller.current;
    if (!el || !audio || audio.paused) return;
    const x = time * pxPerSecond;
    if (x < el.scrollLeft || x > el.scrollLeft + el.clientWidth - 40) {
      el.scrollLeft = Math.max(0, x - 80);
    }
  }, [time, audio, pxPerSecond]);

  const seek = (t: number) => { if (audio) { audio.currentTime = t; void audio.play(); } };
  const ticks = Array.from({ length: Math.floor(duration / 5) + 1 }, (_, i) => i * 5);

  return (
    <div className="timeline">
      <div className="timeline-labels" style={{ width: LABEL_W }}>
        <div className="timeline-axis-label">time</div>
        {lanes.map((l) => <div key={l.name} className="lane-label">{l.name}</div>)}
      </div>
      <div className="timeline-scroll" ref={scroller}>
        <svg width={width} height={22 + lanes.length * LANE_H} role="img"
             aria-label="chord timeline">
          {ticks.map((t) => (
            <g key={t}>
              <line x1={t * pxPerSecond} x2={t * pxPerSecond} y1={14} y2={22 + lanes.length * LANE_H}
                    className="grid" />
              <text x={t * pxPerSecond + 2} y={11} className="tick">{formatTime(t)}</text>
            </g>
          ))}
          {beats.map((b, i) => (
            <line key={`b${i}`} x1={b * pxPerSecond} x2={b * pxPerSecond} y1={18} y2={22}
                  className="beat" />
          ))}
          {lanes.map((lane, li) => {
            const y = 22 + li * LANE_H;
            const bad = reference && lane.segments !== reference
              ? mismatches(lane.segments, reference) : [];
            return (
              <g key={lane.name}>
                {lane.segments.map(([s, e, label], i) => {
                  const x = s * pxPerSecond, w = Math.max(1, (e - s) * pxPerSecond - 1);
                  return (
                    <g key={i} className="seg" onClick={() => seek(s)}>
                      <title>{`${displayLabel(label)}  ${formatTime(s)}–${formatTime(e)}`}</title>
                      <rect x={x} y={y + 3} width={w} height={LANE_H - 8} rx={4}
                            fill={chordColor(label)} />
                      {w > 26 && <text x={x + 5} y={y + LANE_H / 2 + 3} className="seg-label">
                        {displayLabel(label)}</text>}
                    </g>
                  );
                })}
                {bad.map(([s, e, what], i) => (
                  <rect key={`m${i}`} x={s * pxPerSecond} y={y + LANE_H - 5}
                        width={Math.max(2, (e - s) * pxPerSecond)} height={3} className="mismatch">
                    <title>{`differs from reference: ${what}`}</title>
                  </rect>
                ))}
              </g>
            );
          })}
          {audio && <line x1={time * pxPerSecond} x2={time * pxPerSecond} y1={0}
                          y2={22 + lanes.length * LANE_H} className="playhead" />}
        </svg>
      </div>
    </div>
  );
}
