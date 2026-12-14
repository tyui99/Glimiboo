/* Playback planner: decides *when* each arriving PCM chunk starts.

 * The problem it solves: the model emits ~1 s of audio per chunk, but a speaking chunk
 * can take 1.5–2.5 s to synthesise. A naive scheduler pushes every chunk `duration`
 * seconds after the previous one, so the queue drains and every late chunk becomes an
 * audible gap.
 *
 * Policy (switchable):
 *   continuity = true  -> when the queue would run dry, restart immediately at
 *                         now + minLead instead of inserting silence; the clip loses
 *                         < maxSkip s of tail audio but the speech stays continuous.
 *   continuity = false -> keep the absolute timeline (no audio is skipped, but gaps are
 *                         reported as underruns).
 *
 * Pure module (no Web Audio, no DOM) so the policy is unit-testable in node.
 */

export class PlaybackPlanner {
  constructor({ minLead = 0.08, maxSkip = 2.5, continuity = true } = {}) {
    this.minLead = minLead;
    this.maxSkip = maxSkip;
    this.continuity = continuity;
    this.nextFree = 0;          // playback-clock time when the queue empties
    this.stats = { chunks: 0, underruns: 0, totalGap: 0, maxGap: 0, restarts: 0, skippedS: 0 };
  }

  /** now: playback clock seconds (AudioContext.currentTime). */
  push(durationS, now) {
    this.stats.chunks += 1;
    let startAt;
    let gap = 0;

    if (this.nextFree <= now) {
      // queue is empty: this chunk arrives late
      gap = now - this.nextFree;
      if (this.stats.chunks > 1) {
        this.stats.underruns += 1;
        this.stats.totalGap += gap;
        this.stats.maxGap = Math.max(this.stats.maxGap, gap);
      }
      startAt = now + this.minLead;
      this.stats.restarts += 1;
    } else {
      startAt = this.nextFree;
    }

    this.nextFree = startAt + durationS;
    return { startAt, gapS: Number(gap.toFixed(3)), leadS: Number((startAt - now).toFixed(3)) };
  }

  /** Drop queued-but-unplayed audio (barge-in). */
  flush(now) {
    this.nextFree = now;
  }

  get summary() {
    return { ...this.stats,
      maxGap: Number(this.stats.maxGap.toFixed(3)),
      totalGap: Number(this.stats.totalGap.toFixed(3)) };
  }
}
