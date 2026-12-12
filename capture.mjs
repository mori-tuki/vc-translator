const SILENCE_MS = 650;
const MAX_TURN_MS = 15_000;
const RETRY_MS = 250;
const STEREO_FRAME_BYTES = 4;
const MAX_PCM_BYTES = 48_000 * STEREO_FRAME_BYTES * MAX_TURN_MS / 1000;

function toMono16k(pcm) {
  const output = Buffer.alloc(Math.ceil(pcm.length / 12) * 2);
  for (let offset = 0; offset < pcm.length; offset += 12) {
    let sum = 0;
    const end = Math.min(offset + 12, pcm.length);
    for (let sample = offset; sample < end; sample += 2) {
      sum += pcm.readInt16LE(sample);
    }
    output.writeInt16LE(Math.round(sum / ((end - offset) / 2)), offset / 6);
  }
  return output;
}

export function attachCapture({
  receiver, silenceBehavior, makeCodec, getSpeaker, onTurn, stats,
  setTimer = setTimeout, clearTimer = clearTimeout,
}) {
  const streams = new Map();
  const retries = new Map();
  let closed = false;

  function start(user) {
    if (closed || streams.has(user) || !getSpeaker(user)) return;
    clearTimer(retries.get(user));
    retries.delete(user);

    let codec, stream;
    try {
      codec = makeCodec();
      stream = receiver.subscribe(user, { end: { behavior: silenceBehavior, duration: SILENCE_MS } });
    } catch {
      codec?.delete();
      stats.receiveErrors++;
      return;
    }

    const entry = { stream, chunks: [], size: 0, timer: undefined };
    streams.set(user, entry);

    function flush() {
      const pcm = entry.size ? Buffer.concat(entry.chunks, entry.size) : null;
      entry.chunks = [];
      entry.size = 0;
      clearTimer(entry.timer);
      entry.timer = undefined;
      const speaker = !closed && getSpeaker(user);
      if (pcm && speaker) onTurn({ speaker, pcm: toMono16k(pcm).toString('base64') });
    }

    stream.on('data', packet => {
      if (closed || !getSpeaker(user)) return;
      stats.packets++;
      let pcm;
      try {
        pcm = Buffer.from(codec.decode(packet));
        if (pcm.length % STEREO_FRAME_BYTES) throw new Error();
      } catch {
        stats.decodeErrors++;
        return;
      }

      for (let offset = 0; offset < pcm.length;) {
        const end = Math.min(offset + MAX_PCM_BYTES - entry.size, pcm.length);
        entry.chunks.push(pcm.subarray(offset, end));
        entry.size += end - offset;
        offset = end;
        if (entry.size === MAX_PCM_BYTES) flush();
        else if (entry.timer === undefined) entry.timer = setTimer(flush, MAX_TURN_MS);
      }
    });

    stream.on('error', () => { stats.receiveErrors++; });
    stream.once('end', flush);
    stream.once('close', () => {
      flush();
      codec.delete();
      streams.delete(user);
      if (!closed && receiver.speaking.users.has(user)) {
        const timer = setTimer(() => {
          retries.delete(user);
          if (receiver.speaking.users.has(user)) start(user);
        }, RETRY_MS);
        retries.set(user, timer);
      }
    });
  }

  receiver.speaking.on('start', start);
  for (const user of receiver.speaking.users.keys()) start(user);

  return {
    close() {
      closed = true;
      receiver.speaking.off('start', start);
      for (const timer of retries.values()) clearTimer(timer);
      retries.clear();
      for (const entry of streams.values()) {
        clearTimer(entry.timer);
        entry.stream.destroy();
      }
    },
  };
}
