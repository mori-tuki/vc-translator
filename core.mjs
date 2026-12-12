import { parseEnv } from 'node:util';
import { escapeMarkdown } from 'discord.js';

const MAX_WAITING = 8;
const DEFAULT_MAX_HOURS = 3;
const MESSAGE_LIMIT = 1900;
const FAILED_SUFFIX = '\n（翻訳失敗 / translation failed）';

export function discordSettings(text, env = process.env) {
  // Only the worker selects the translator and loads its credentials.
  const names = ['DISCORD_BOT_TOKEN', 'IGNORE_USER_IDS', 'MAX_HOURS', 'PYTHON'];
  const fields = text.split(/\r?\n/).filter(line =>
    names.includes(line.split('=', 1)[0].trim().replace(/^export\s+/, '')));
  const file = parseEnv(fields.join('\n'));
  return Object.fromEntries(names.map(name => [name, env[name] ?? file[name]]));
}

const destinations = new Map([
  ['local', ['翻訳も起動した人の PC の中だけで行います', "Translation also runs only on the host's PC"]],
  ['anthropic-api', ['文字にした文と表示名を Anthropic の API に送ります', 'Transcripts and display names go to the Anthropic API']],
  ['openai-api', ['文字にした文と表示名を OpenAI の API に送ります', 'Transcripts and display names go to the OpenAI API']],
  ['claude-cli', ['文字にした文と表示名を起動した人の Claude サブスクで Anthropic に送ります', "Transcripts and display names go to Anthropic via the host's Claude subscription"]],
  ['codex-cli', ['文字にした文と表示名を起動した人の ChatGPT サブスクで OpenAI に送ります', "Transcripts and display names go to OpenAI via the host's ChatGPT subscription (Codex)"]],
  // The translator failed its startup check: originals only, nothing goes to a translation service.
  ['none', ['翻訳役が使えないため、いまは訳を付けずに原文だけを投稿します（文字にした文はどこにも送りません）', 'Translation is unavailable, so only transcripts are posted for now (nothing is sent to a translation service)']],
]);

export function joinNotice(kind) {
  const [ja, en] = destinations.get(kind);
  return [
    '🌐 通訳ボットがこのボイスチャンネルに入りました。話した内容を文字にして、日本語⇄英語の訳をここに投稿します。',
    '・音声は起動した人のPCの中だけで文字にし、保存しません',
    '・' + ja,
    '・機械の訳なので、まちがうことがあります',
    '訳されたくないときは、ミュートにするか起動した人に声をかけてください。',
    '',
    '🌐 A translation bot has joined this voice channel. It transcribes speech and posts JA⇄EN translations here.',
    "- Audio is transcribed locally on the host's PC and is never saved",
    '- ' + en,
    '- This is machine translation and may contain mistakes',
    "If you'd rather not be translated, mute yourself or tell the host.",
  ].join('\n');
}

export const LEAVE_NOTICE = '通訳を終わりました / Translation stopped.';

export function message(content) {
  return { content, allowedMentions: { parse: [] } };
}

function clip(text, suffix) {
  return text.slice(0, MESSAGE_LIMIT - suffix.length).replace(/[\uD800-\uDBFF]$/u, '') + suffix;
}

export function turnMessage(speaker, result) {
  const original = '**' + escapeMarkdown(speaker) + '**：' + result.original;
  const translation = result.translation ? '\n→ ' + result.translation : '';
  const suffix = result.translation_failed ? FAILED_SUFFIX : '';
  return message(clip(original + translation, suffix));
}

export function createTurnQueue(handle, onError) {
  const pending = [];
  let running;
  let closed = false;

  async function drain() {
    try {
      while (pending.length) {
        const translate = pending.length <= MAX_WAITING;
        const turn = pending.shift();
        try {
          await handle(turn, translate);
        } catch {
          onError();
        }
      }
    } finally {
      running = undefined;
    }
  }

  return {
    push(turn) {
      if (closed) return;
      pending.push(turn);
      running ??= Promise.resolve().then(drain);
    },
    close() {
      closed = true;
      pending.length = 0;
      return running;
    },
  };
}

export function limitNotice(hours) {
  return '上限の ' + hours + ' 時間になったので通訳を終わります / Reached the ' + hours
    + '-hour limit (MAX_HOURS).';
}

export function translationMessage(speaker, translation) {
  return message(clip('**' + escapeMarkdown(speaker) + '** → ' + translation, ''));
}

// IGNORE_USER_IDS: comma-separated Discord user IDs whose voice is never transcribed.
export function parseUserIds(value = '') {
  const ids = value.split(',').map(id => id.trim()).filter(Boolean);
  if (ids.some(id => !/^\d+$/.test(id))) throw new Error('IGNORE_USER_IDS');
  return new Set(ids);
}

// MAX_HOURS: stop this long after startup (default 3, up to 24).
export function parseMaxHours(value = '') {
  if (!value.trim()) return DEFAULT_MAX_HOURS;
  const hours = Number(value);
  if (!(hours > 0 && hours <= 24)) throw new Error('MAX_HOURS');
  return hours;
}

// Who gets transcribed: humans in the voice channel who are not on IGNORE_USER_IDS.
export function speakerName(userId, member, ignoredUsers) {
  if (ignoredUsers.has(userId) || !member || member.user.bot) return null;
  return member.displayName;
}
