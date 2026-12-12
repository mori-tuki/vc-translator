import { spawn } from 'node:child_process';
import { once } from 'node:events';
import { existsSync, readFileSync } from 'node:fs';
import { createInterface } from 'node:readline';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';
import { ChannelType, Client, Events, GatewayIntentBits } from 'discord.js';
import {
  EndBehaviorType, VoiceConnectionStatus, entersState, joinVoiceChannel,
} from '@discordjs/voice';
import OpusScript from 'opusscript';
import { attachCapture } from './capture.mjs';
import {
  createTurnQueue, discordSettings, joinNotice, LEAVE_NOTICE, limitNotice, message, parseMaxHours, parseUserIds,
  speakerName, translationMessage, turnMessage,
} from './core.mjs';

const EMPTY_MS = 120_000;
const WORKER_STOP_MS = 12_000;
const READY_MS = 30_000;
const ROOT = fileURLToPath(new URL('.', import.meta.url));
const ENV_FILE = fileURLToPath(new URL('.env', import.meta.url));
const VENV_PYTHON = fileURLToPath(new URL(
  process.platform === 'win32' ? '.venv/Scripts/python.exe' : '.venv/bin/python', import.meta.url,
));

function pythonExecutable() {
  if (process.env.PYTHON) return process.env.PYTHON;
  return existsSync(VENV_PYTHON) ? VENV_PYTHON : 'python';
}

function startWorker(onUnexpectedExit, onTranslation) {
  const env = { ...process.env, PYTHONIOENCODING: 'utf-8' };
  for (const name of Object.keys(env)) {
    if (name.toUpperCase() === 'DISCORD_BOT_TOKEN') delete env[name];
  }
  const child = spawn(pythonExecutable(), ['-B', '-u', 'worker.py'], { cwd: ROOT, env, windowsHide: true });
  let reply;
  let stopping = false;
  let didClose = false;
  let resolveClosed;

  const closed = new Promise(resolve => { resolveClosed = resolve; });
  const ready = new Promise((resolve, reject) => { reply = { resolve, reject }; });

  function fail() {
    reply?.reject(new Error('Worker unavailable'));
    reply = undefined;
  }

  child.once('error', fail);
  child.once('close', () => {
    didClose = true;
    fail();
    resolveClosed();
    if (!stopping) onUnexpectedExit();
  });
  child.stdin.on('error', fail);

  createInterface({ input: child.stdout }).on('line', line => {
    let frame;
    try {
      frame = JSON.parse(line);
    } catch {
      fail();
      return;
    }
    // Codex translations arrive later, separately from the request/reply pair.
    if (frame?.type === 'translation') {
      onTranslation(frame);
      return;
    }
    if (!reply) return;
    const { resolve, reject } = reply;
    reply = undefined;
    if (frame.type === 'ready' || frame.type === 'result') resolve(frame);
    else reject(new Error('Worker request failed'));
  });
  createInterface({ input: child.stderr }).on('line', line => {
    if (line.startsWith('vc-translator: ')) console.error(line);
  });

  return {
    ready,
    request(input) {
      if (reply || stopping || didClose) return Promise.reject(new Error('Worker unavailable'));
      return new Promise((resolve, reject) => {
        reply = { resolve, reject };
        child.stdin.write(JSON.stringify(input) + '\n');
      });
    },
    async close() {
      stopping = true;
      if (didClose) return;
      child.stdin.end();
      const timer = setTimeout(() => child.kill(), WORKER_STOP_MS);
      try { await closed; }
      finally { clearTimeout(timer); }
    },
  };
}

async function run(voiceId, textId, token, { ignoredUsers, maxHours }) {
  const client = new Client({
    intents: [GatewayIntentBits.Guilds, GatewayIntentBits.GuildVoiceStates],
    allowedMentions: { parse: [] },
  });
  const stats = { packets: 0, receiveErrors: 0, decodeErrors: 0, posted: 0, failed: 0 };
  const started = Date.now();
  const lifecycle = new AbortController();
  let connection, capture, turns, channel, emptyTimer, worker, announcement;
  let stopping, stopReason;
  let stage = 'worker';
  let nextId = 0;
  const waitingSpeakers = new Map();
  const limitTimer = setTimeout(() => {
    stopReason = limitNotice(maxHours);
    console.error('vc-translator: stopping after the ' + maxHours + '-hour limit (MAX_HOURS)');
    void stop();
  }, maxHours * 3_600_000);

  function postTranslation(frame) {
    const speaker = waitingSpeakers.get(frame.id);
    waitingSpeakers.delete(frame.id);
    if (!speaker || stopping || !channel) return;
    if (typeof frame.translation !== 'string' || !frame.translation) {
      stats.failed++;
      return;
    }
    channel.send(translationMessage(speaker, frame.translation))
      .then(() => { stats.posted++; }, () => { stats.failed++; });
  }

  function stop() {
    if (stopping) return stopping;
    stopping = Promise.resolve().then(async () => {
      lifecycle.abort();
      clearTimeout(emptyTimer);
      clearTimeout(limitTimer);
      capture?.close();
      const drained = turns?.close();
      const workerClosed = worker?.close();
      try {
        await announcement;
        await drained;
        if (announcement) {
          await channel.send(message(stopReason ? stopReason + '\n' + LEAVE_NOTICE : LEAVE_NOTICE));
        }
      } catch {
        console.error('vc-translator: shutdown post failed');
      } finally {
        if (connection && connection.state.status !== VoiceConnectionStatus.Destroyed) {
          connection.destroy();
        }
        await client.destroy();
        await workerClosed;
        console.error('vc-translator: ' + JSON.stringify({
          ...stats, seconds: (Date.now() - started) / 1000,
        }));
      }
    });
    return stopping;
  }

  function fatal() {
    if (stopping) return;
    console.error('vc-translator: ' + stage + ' failed');
    process.exitCode = 1;
    void stop();
  }

  process.on('SIGINT', stop);
  process.on('SIGTERM', stop);
  client.on(Events.Error, fatal);

  try {
    worker = startWorker(() => {
      stage = 'worker';
      fatal();
    }, postTranslation);
    const ready = await worker.ready;
    if (ready.type !== 'ready') throw new Error();
    const notice = joinNotice(ready.translator);
    if (ready.translator === 'none') {
      console.error('vc-translator: 翻訳役が使えないので原文だけ投稿します / translator unavailable; posting originals only');
    }
    if (stopping) return;

    stage = 'Discord login';
    await client.login(token);
    if (stopping) return;
    if (!client.isReady()) {
      await once(client, Events.ClientReady, {
        signal: AbortSignal.any([lifecycle.signal, AbortSignal.timeout(READY_MS)]),
      });
    }
    if (stopping) return;

    stage = 'channel lookup';
    const voice = await client.channels.fetch(voiceId);
    if (stopping) return;
    if (voice?.type !== ChannelType.GuildVoice || !voice.joinable) throw new Error();
    channel = textId ? await client.channels.fetch(textId) : voice;
    if (stopping) return;
    if (!channel?.isSendable() || channel.guildId !== voice.guildId) throw new Error();

    stage = 'voice connection';
    connection = joinVoiceChannel({
      channelId: voice.id, guildId: voice.guild.id,
      adapterCreator: voice.guild.voiceAdapterCreator,
      selfDeaf: false, selfMute: true, daveEncryption: true,
    });
    connection.on('error', () => { stats.receiveErrors++; });
    const watchState = (status, ms) => entersState(connection, status,
      AbortSignal.any([lifecycle.signal, AbortSignal.timeout(ms)]));
    await watchState(VoiceConnectionStatus.Ready, READY_MS);
    if (stopping) return;

    stage = 'join announcement';
    announcement = channel.send(message(notice));
    await announcement;
    if (stopping) return;

    stage = 'voice session';
    connection.on(VoiceConnectionStatus.Disconnected, () => {
      void Promise.any([
        watchState(VoiceConnectionStatus.Signalling, 5_000),
        watchState(VoiceConnectionStatus.Connecting, 5_000),
        watchState(VoiceConnectionStatus.Ready, 5_000),
      ]).catch(fatal);
    });
    connection.on(VoiceConnectionStatus.Destroyed, fatal);

    turns = createTurnQueue(async (turn, translate) => {
      const id = ++nextId;
      waitingSpeakers.set(id, turn.speaker);
      let result;
      try {
        result = await worker.request({ id, ...turn, translate });
      } finally {
        if (!result?.translation_pending) waitingSpeakers.delete(id);
      }
      if (result.original && !stopping) {
        await channel.send(turnMessage(turn.speaker, result));
        stats.posted++;
      }
    }, () => { if (!stopping) stats.failed++; });

    capture = attachCapture({
      receiver: connection.receiver,
      silenceBehavior: EndBehaviorType.AfterSilence,
      makeCodec: () => new OpusScript(48_000, 2, OpusScript.Application.VOIP),
      getSpeaker: user => speakerName(user, voice.members.get(user), ignoredUsers),
      onTurn: turn => turns.push(turn),
      stats,
    });

    const checkEmpty = () => {
      if (stopping) return;
      if (voice.members.some(member => !member.user.bot)) {
        clearTimeout(emptyTimer);
        emptyTimer = undefined;
      } else {
        emptyTimer ??= setTimeout(stop, EMPTY_MS);
      }
    };
    client.on(Events.VoiceStateUpdate, (before, after) => {
      if (after.id === client.user.id && before.channelId === voice.id && after.channelId !== voice.id) {
        void stop();
        return;
      }
      if (before.channelId === voice.id || after.channelId === voice.id) checkEmpty();
    });
    checkEmpty();
  } catch {
    fatal();
  } finally {
    if (stopping) await stopping;
  }
}

try {
  const { values } = parseArgs({ options: { voice: { type: 'string' }, text: { type: 'string' } } });
  if (!/^\d+$/.test(values.voice ?? '') || (values.text !== undefined && !/^\d+$/.test(values.text))) {
    console.error('Usage: node index.mjs --voice <VC_ID> [--text <TEXT_ID>]');
    process.exitCode = 1;
  } else {
    const config = discordSettings(existsSync(ENV_FILE) ? readFileSync(ENV_FILE, 'utf8') : '');
    if (config.PYTHON) process.env.PYTHON = config.PYTHON;
    let options;
    try {
      options = {
        ignoredUsers: parseUserIds(config.IGNORE_USER_IDS),
        maxHours: parseMaxHours(config.MAX_HOURS),
      };
    } catch (error) {
      console.error('vc-translator: check ' + error.message + ' in .env (IDs: digits, comma-separated; hours: 0-24)');
    }
    if (!options) {
      process.exitCode = 1;
    } else if (!config.DISCORD_BOT_TOKEN) {
      console.error('vc-translator: set DISCORD_BOT_TOKEN in .env or the environment');
      process.exitCode = 1;
    } else {
      await run(values.voice, values.text, config.DISCORD_BOT_TOKEN, options);
    }
  }
} catch {
  console.error('vc-translator: startup failed');
  process.exitCode = 1;
}
