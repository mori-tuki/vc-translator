import assert from 'node:assert/strict';
import { EventEmitter, once } from 'node:events';
import { PassThrough } from 'node:stream';
import test from 'node:test';
import { AudioReceiveStream, EndBehaviorType } from '@discordjs/voice';
import { attachCapture } from './capture.mjs';
import { createTurnQueue, joinNotice, LEAVE_NOTICE, message, turnMessage } from './core.mjs';

function setup(makeStream = () => new PassThrough({ objectMode: true })) {
  const stats = { packets: 0, receiveErrors: 0, decodeErrors: 0 };
  const speaking = Object.assign(new EventEmitter(), { users: new Map() });
  const subscriptions = [];
  const output = [];
  const timers = new Map();

  const capture = attachCapture({
    receiver: {
      speaking,
      subscribe(user, options) {
        const stream = makeStream(options);
        subscriptions.push({ user, options, stream });
        return stream;
      },
    },
    silenceBehavior: EndBehaviorType.AfterSilence,
    makeCodec: () => ({ decode: packet => packet, delete() {} }),
    getSpeaker: user => user === 'human' ? 'Speaker' : null,
    onTurn: turn => output.push(turn),
    stats,
    setTimer(fn, ms) {
      const token = Symbol();
      timers.set(token, { fn, ms });
      return token;
    },
    clearTimer(token) { timers.delete(token); },
  });

  function start(user = 'human') {
    speaking.users.set(user, true);
    speaking.emit('start', user);
    return subscriptions.at(-1)?.stream;
  }

  function tick(ms) {
    for (const [token, timer] of [...timers]) {
      if (timer.ms !== ms) continue;
      timers.delete(token);
      timer.fn();
    }
  }

  return { start, tick, speaking, subscriptions, output, capture, stats };
}

test('uses the Discord receiver silence boundary at 650 ms and flushes once', async t => {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const ctx = setup(options => new AudioReceiveStream(options));
  const stream = ctx.start();
  const { end } = ctx.subscriptions[0].options;
  assert.deepEqual(end, { behavior: EndBehaviorType.AfterSilence, duration: 650 });
  const pcm = Buffer.alloc(12);
  [10, 20, 30, 40, 50, 60].forEach((sample, index) => pcm.writeInt16LE(sample, index * 2));
  stream.push(pcm);
  t.mock.timers.tick(649);
  assert.equal(ctx.output.length, 0);
  ctx.speaking.users.clear();
  const closed = once(stream, 'close');
  t.mock.timers.tick(1);
  await closed;
  assert.equal(ctx.output.length, 1);
  assert.equal(Buffer.from(ctx.output[0].pcm, 'base64').readInt16LE(), 35);
  ctx.capture.close();
});

test('cuts a continuous stream at 15 seconds and keeps remaining PCM', () => {
  const ctx = setup();
  ctx.start().write(Buffer.alloc(48_000 * 4 * 15 + 12));
  assert.equal(Buffer.from(ctx.output[0].pcm, 'base64').length, 16_000 * 2 * 15);
  ctx.tick(15_000);
  assert.equal(Buffer.from(ctx.output[1].pcm, 'base64').length, 2);
  ctx.capture.close();
});

test('flushes the turn by elapsed time even when packets are sparse', () => {
  const ctx = setup();
  ctx.start().write(Buffer.alloc(12));
  ctx.tick(15_000);
  assert.equal(ctx.output.length, 1);
  ctx.capture.close();
});

test('re-subscribes 250 ms after a stream closes while its speaker is active', async () => {
  const ctx = setup();
  const stream = ctx.start();
  const closed = once(stream, 'close');
  stream.destroy();
  await closed;
  assert.equal(ctx.subscriptions.length, 1);
  ctx.tick(250);
  assert.equal(ctx.subscriptions.length, 2);
  ctx.capture.close();
});

test('ignores bots and cancels buffered audio when capture closes', async () => {
  const ctx = setup();
  ctx.start('bot');
  assert.equal(ctx.subscriptions.length, 0);
  const human = ctx.start();
  human.write(Buffer.alloc(12));
  const closed = once(human, 'close');
  ctx.capture.close();
  await closed;
  assert.deepEqual(ctx.output, []);
});

test('disables mentions for both notices and utterances and limits message size', () => {
  for (const payload of [
    message(joinNotice('local')), message(LEAVE_NOTICE),
    turnMessage('@everyone', { original: '@here', translation: '@everyone' }),
  ]) {
    assert.deepEqual(payload.allowedMentions, { parse: [] });
  }
  const failure = turnMessage('話者', { original: '🎙'.repeat(2000), translation_failed: true });
  assert.ok(failure.content.length <= 1900);
  assert.ok(failure.content.endsWith('（翻訳失敗 / translation failed）'));
  assert.doesNotMatch(failure.content, /[\uD800-\uDBFF]\n/u);
});

test('keeps arrival order and skips translation for the oldest turns above eight waiting', async () => {
  const handled = [];
  let release;
  const gate = new Promise(resolve => { release = resolve; });
  let finish;
  const finished = new Promise(resolve => { finish = resolve; });
  const queue = createTurnQueue(async (id, translate) => {
    handled.push([id, translate]);
    if (id === 0) await gate;
    if (id === 10) finish();
  }, () => assert.fail('unexpected handler failure'));
  queue.push(0);
  await Promise.resolve();
  for (let id = 1; id <= 10; id++) queue.push(id);
  release();
  await finished;
  await queue.close();
  assert.deepEqual(handled, Array.from({ length: 11 }, (_, id) => [id, id !== 1 && id !== 2]));
});
