import assert from 'node:assert/strict';
import test from 'node:test';
import {
  discordSettings, joinNotice, limitNotice, message, parseMaxHours, parseUserIds,
  speakerName, translationMessage, turnMessage,
} from './core.mjs';

test('Discord settings exclude translator secrets and preserve environment overrides', () => {
  const config = discordSettings('DISCORD_BOT_TOKEN=example\nMAX_HOURS=5\nOPENAI_API_KEY=test\nANTHROPIC_API_KEY=test', { MAX_HOURS: '2' });
  assert.equal(config.DISCORD_BOT_TOKEN, 'example');
  assert.equal(config.MAX_HOURS, '2');
  assert.equal('OPENAI_API_KEY' in config || 'ANTHROPIC_API_KEY' in config, false);
});

test('mandatory notice identifies the actual destination in both languages', () => {
  for (const [kind, ja, en] of [
    ['local', '翻訳も起動した人の PC の中だけ', 'only on the host'],
    ['anthropic-api', 'Anthropic の API', 'Anthropic API'],
    ['openai-api', 'OpenAI の API', 'OpenAI API'],
    ['claude-cli', 'Claude サブスク', 'Claude subscription'],
    ['codex-cli', 'ChatGPT サブスク', 'ChatGPT subscription'],
    ['none', '原文だけを投稿', 'only transcripts are posted'],
  ]) {
    const posted = message(joinNotice(kind));
    assert.ok(posted.content.includes(ja) && posted.content.includes(en));
    assert.deepEqual(posted.allowedMentions, { parse: [] });
  }
  assert.throws(() => joinNotice('unknown'));
});

test('IGNORE_USER_IDS parses comma-separated IDs and rejects anything else', () => {
  assert.deepEqual(parseUserIds(), new Set());
  assert.deepEqual(parseUserIds(' 111, 222 ,,'), new Set(['111', '222']));
  assert.throws(() => parseUserIds('111,someone'), /IGNORE_USER_IDS/);
});

test('ignored users, bots, and people outside the channel are not transcribed', () => {
  const ignored = parseUserIds('111');
  const human = { displayName: 'Speaker', user: { bot: false } };
  assert.equal(speakerName('222', human, ignored), 'Speaker');
  assert.equal(speakerName('111', human, ignored), null);
  assert.equal(speakerName('333', { displayName: 'Bot', user: { bot: true } }, ignored), null);
  assert.equal(speakerName('444', undefined, ignored), null);
});

test('MAX_HOURS defaults to 3 and accepts 0 < hours <= 24', () => {
  assert.equal(parseMaxHours(), 3);
  assert.equal(parseMaxHours(' '), 3);
  assert.equal(parseMaxHours('1.5'), 1.5);
  for (const value of ['0', '-1', '25', 'abc']) {
    assert.throws(() => parseMaxHours(value), /MAX_HOURS/, value);
  }
  assert.match(limitNotice(3), /3 時間.*3-hour limit/s);
});

test('display names are escaped on both the original and the late translation', () => {
  const speaker = '**X** ||spoiler|| _y_ @everyone';
  const name = String.raw`**\*\*X\*\* \|\|spoiler\|\| \_y\_ @everyone**`;
  assert.deepEqual(turnMessage(speaker, { original: 'Hello', translation: 'こんにちは' }), {
    content: name + '：Hello\n→ こんにちは', allowedMentions: { parse: [] },
  });
  assert.deepEqual(translationMessage(speaker, '@here'), {
    content: name + ' → @here', allowedMentions: { parse: [] },
  });
});

test('late Codex translations never mention anyone and stay under the limit', () => {
  const posted = translationMessage('@everyone', 'x'.repeat(5000));
  assert.deepEqual(posted.allowedMentions, { parse: [] });
  assert.ok(posted.content.startsWith('**@everyone** → '));
  assert.equal(posted.content.length, 1900);
});

test('a pending Codex result posts the original without a failure note', () => {
  const posted = turnMessage('Speaker', {
    original: 'こんにちは', translation: null, translation_pending: true, translation_failed: false,
  });
  assert.equal(posted.content, '**Speaker**：こんにちは');
});
