// Unit test for the playback planner (node, no browser).
//   node tests/test_audio_planner.mjs
import assert from 'node:assert';
import { PlaybackPlanner } from '../web/audio_planner.js';

// 1) healthy cadence: chunks arrive faster than they play -> no gaps, strict queueing
{
  const p = new PlaybackPlanner();
  let now = 0;
  for (let i = 0; i < 5; i++) {
    const plan = p.push(1.0, now);
    assert.equal(plan.gapS, 0, 'no gap while the queue is ahead');
    now += 0.8;                      // arrives every 0.8 s, plays for 1.0 s
  }
  assert.equal(p.summary.underruns, 0);
  assert.equal(p.summary.maxGap, 0);
}

// 2) starving cadence: speaking chunks that take 1.7 s to produce 1.0 s of audio
{
  const p = new PlaybackPlanner();
  let now = 0;
  const plans = [];
  for (let i = 0; i < 5; i++) {
    plans.push(p.push(1.0, now));
    now += 1.7;
  }
  assert.equal(p.summary.underruns, 4, 'every chunk after the first arrives late');
  assert.ok(p.summary.maxGap > 0.5, 'gap reported, got ' + p.summary.maxGap);
  // continuity policy must still schedule every late chunk immediately
  for (const plan of plans) assert.ok(plan.leadS >= 0 && plan.leadS < 0.2, 'lead is small: ' + plan.leadS);
}

// 3) flush resets the clock (barge-in), next chunk starts with a fresh lead
{
  const p = new PlaybackPlanner();
  p.push(1.0, 0);
  p.flush(0.3);
  const plan = p.push(1.0, 0.31);
  assert.ok(plan.startAt >= 0.31 && plan.startAt <= 0.4, 'restart after flush, got ' + plan.startAt);
}

// 4) summary numbers are finite and rounded
{
  const p = new PlaybackPlanner();
  p.push(1.0, 0);
  p.push(1.0, 1.5);
  const s = p.summary;
  assert.equal(typeof s.maxGap, 'number');
  assert.ok(Number.isFinite(s.maxGap));
  assert.ok(s.totalGap >= s.maxGap);
}

console.log('audio planner: 4 groups of assertions passed');
