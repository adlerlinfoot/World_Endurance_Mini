"use strict";

(() => {
  const HORIZON = 220;
  const FADE_START = 110;
  const COCKPIT_EXTERIOR_GAIN = 1.41;
  const RADIO_GAIN = 2.80;
  const ONBOARD_TITLE = /on.?board|in.?car|cockpit|driver.?view|\bpov\b/i;
  const NON_COCKPIT_TITLE = /track.?side|fly.?by|pass.?by|exterior|external|off.?board|gameplay|sim.?racing|gran turismo|assetto corsa|iracing|forza motorsport|le mans ultimate/i;
  const rosterOrder = new Intl.Collator(undefined, { numeric: true });
  const RATIOS = [3.10, 2.35, 1.85, 1.50, 1.25, 1.06];
  const PROFILES = {
    Toyota: "toyota_v6", BMW: "bmw_v8", Ferrari: "ferrari_v6", Cadillac: "cadillac_v8",
    Alpine: "alpine_v6", Peugeot: "peugeot_v6", Aston: "aston_v12", Genesis: "genesis_v8",
    Porsche: "porsche_v8",
  };
  const GT3_PROFILES = {
    Porsche: "porsche_gt3", Ferrari: "ferrari_gt3", Ford: "ford_gt3", Corvette: "corvette_gt3",
    Lexus: "lexus_gt3", Aston: "aston_gt3", McLaren: "mclaren_gt3", BMW: "bmw_gt3",
    "Mercedes-AMG": "mercedes_gt3", Lamborghini: "lamborghini_gt3",
  };
  const HYBRIDS = new Set(["Toyota", "BMW", "Ferrari", "Cadillac", "Alpine", "Peugeot", "Genesis"]);
  const clamp = (value, low, high) => Math.max(low, Math.min(value, high));
  const target = (param, value, time, ease = 0.08) => param.setTargetAtTime(value, time, ease);
  const signedDistance = (delta, length) => ((delta + length / 2) % length + length) % length - length / 2;

  function attenuation(distance) {
    if (distance >= HORIZON) return 0;
    const edge = distance <= FADE_START ? 1
      : 0.5 * (1 + Math.cos(Math.PI * (distance - FADE_START) / (HORIZON - FADE_START)));
    return 0.62 * edge * (24 / (24 + distance)) ** 1.10;
  }

  function nearbyCars(cars, focus, length, limit = 4) {
    if (!focus) return [];
    const y = focus.visualY ?? focus.y;
    const neighbors = [];
    for (const car of cars) {
      if (car.id === focus.id || car.dnf) continue;
      const ds = signedDistance((car.visualY ?? car.y) - y, length);
      const dx = car.x - focus.x;
      const d = Math.hypot(ds, 4.5 * dx);
      if (d >= HORIZON) continue;
      neighbors.push({ car, ds, d, pan: clamp(dx / 2.2, -0.85, 0.85), dv: car.v - focus.v });
    }
    return neighbors.sort((a, b) => a.d - b.d || a.car.id.localeCompare(b.car.id)).slice(0, limit);
  }

  function make(car) {
    return car.model.split(" ", 1)[0];
  }

  function profile(car) {
    return car.class === "HY" ? PROFILES[make(car)] || "generic_hy" : GT3_PROFILES[make(car)] || "generic_gt3";
  }

  function gearbox(speed, category, gear) {
    const redline = 8500, downshift = 5850;
    const input = speed * (category === "HY" ? 84 : 99);
    while (gear < RATIOS.length - 1 && input * RATIOS[gear] >= redline) gear++;
    while (gear > 0 && input * RATIOS[gear] < downshift) gear--;
    return { gear, rpm: clamp(input * RATIOS[gear], 1350, 8950) };
  }

  function variation(seed, count) {
    let hash = 0;
    for (const letter of seed) hash = (Math.imul(hash, 31) + letter.charCodeAt(0)) >>> 0;
    return hash % count;
  }

  function onboardSegment(buffer, curated) {
    const rate = buffer.sampleRate, guard = Math.round(0.04 * rate);
    if (curated && buffer.length > rate) return { buffer, start: guard, end: buffer.length - guard };

    // Older manifests contain shorter pulls. Use the longest stable part
    // of each recording so shifts and lift-off transients stay out of the loop.
    const input = buffer.getChannelData(0), frameSize = Math.round(0.05 * rate);
    const frames = [];
    for (let begin = guard; begin + frameSize <= input.length - guard; begin += frameSize) {
      let power = 0, difference = 0;
      for (let i = begin + 1; i < begin + frameSize; i++) {
        power += input[i] ** 2;
        difference += (input[i] - input[i - 1]) ** 2;
      }
      frames.push({ rms: Math.sqrt(power / (frameSize - 1)), brightness: Math.sqrt(difference / Math.max(power, 1e-12)) });
    }
    const floor = Math.max(0.018, 0.27 * Math.max(...frames.map(frame => frame.rms)));
    let best = null, bestScore = -Infinity;
    for (let i = 0; i < frames.length; i++) {
      const window = frames.slice(i, i + 28);
      let minLevel = Infinity, maxLevel = 0, minTone = Infinity, maxTone = 0;
      for (const [j, frame] of window.entries()) {
        minLevel = Math.min(minLevel, frame.rms);
        maxLevel = Math.max(maxLevel, frame.rms);
        minTone = Math.min(minTone, frame.brightness);
        maxTone = Math.max(maxTone, frame.brightness);
        if (minLevel < floor || minLevel < 0.57 * maxLevel || minTone < 0.71 * maxTone) break;
        if (j < 8) continue;
        const score = (j + 1) / 28 + 0.25 * minLevel / maxLevel + 0.25 * minTone / maxTone;
        if (score > bestScore) {
          best = { buffer, start: guard + i * frameSize, end: guard + (i + j + 1) * frameSize };
          bestScore = score;
        }
      }
    }
    return best;
  }

  function engineLoop(ctx, segments) {
    if (!segments.length) return null;
    const rate = segments[0].buffer.sampleRate, fade = Math.round(0.09 * rate);
    const length = segments.reduce((total, segment) => total + segment.end - segment.start - fade, 0);
    const channels = Math.max(...segments.map(segment => segment.buffer.numberOfChannels));
    const loop = ctx.createBuffer(channels, length, rate);
    const trims = segments.map(({ buffer, start, end }) => {
      let energy = 0;
      const channel = buffer.getChannelData(0);
      for (let i = start; i < end; i++) energy += channel[i] ** 2;
      return clamp(0.19 / Math.sqrt(energy / (end - start)), 0.35, 2.6);
    });
    for (let channel = 0; channel < channels; channel++) {
      const output = loop.getChannelData(channel);
      let offset = 0;
      for (const [i, segment] of segments.entries()) {
        const nextIndex = (i + 1) % segments.length;
        const next = segments[nextIndex];
        const current = segment.buffer.getChannelData(Math.min(channel, segment.buffer.numberOfChannels - 1));
        const coming = next.buffer.getChannelData(Math.min(channel, next.buffer.numberOfChannels - 1));
        for (let frame = segment.start + fade; frame < segment.end - fade; frame++) {
          output[offset++] = current[frame] * trims[i];
        }
        for (let frame = 0; frame < fade; frame++) {
          const angle = (Math.PI / 2) * frame / (fade - 1);
          output[offset++] = Math.cos(angle) * current[segment.end - fade + frame] * trims[i]
            + Math.sin(angle) * coming[next.start + frame] * trims[nextIndex];
        }
      }
    }
    return loop;
  }

  function isOnboard(clip) {
    return (!clip?.perspective || clip.perspective === "onboard") && ONBOARD_TITLE.test(clip?.title || "")
      && !NON_COCKPIT_TITLE.test(clip?.title || "");
  }

  function synthesizeEffect(ctx, state) {
    const hz = 22050;
    const ev = state === "ev_whine";
    const bump = state === "ice_bump_start";
    const duration = ev ? 1 : 0.55;
    const buffer = ctx.createBuffer(1, Math.round(hz * duration), hz);
    const samples = buffer.getChannelData(0);
    const tau = 2 * Math.PI, sin = Math.sin;
    let seed = 1979, lowNoise = 0;
    for (let i = 0; i < samples.length; i++) {
      const t = i / hz, u = t / duration;
      let sample;
      if (ev) {
        const phase = tau * 680 * t;
        sample = 0.22 * sin(phase) + 0.07 * sin(1.5 * phase) + 0.04 * sin(2 * phase);
        sample *= 0.92 + 0.08 * sin(tau * 6 * t);
      } else {
        seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
        lowNoise = 0.75 * lowNoise + 0.25 * (seed / 2147483648 - 1);
        const envelope = Math.exp(-2.5 * u);
        const chirp = tau * (70 + 130 * u) * t;
        sample = bump ? 0.42 * sin(chirp) + 0.24 * lowNoise + 0.12 * sin(chirp * 3)
          : 0.42 * lowNoise * (0.55 + 0.45 * sin(tau * 39 * t)) + 0.14 * sin(chirp * 2.7);
        sample *= envelope * Math.min(1, 30 * u, 35 * (1 - u));
      }
      samples[i] = sample;
    }
    return buffer;
  }

  class Samples {
    constructor(ctx) {
      this.ctx = ctx;
      this.fallbacks = new Map();
      this.files = new Map();
      this.ready = new Map();
      this.engines = new Map();
      this.manifest = fetch("/static/audio/manifest.json").then(r => r.ok ? r.json() : {}).catch(() => ({}));
    }

    fallback(state) {
      if (!this.fallbacks.has(state)) this.fallbacks.set(state, synthesizeEffect(this.ctx, state));
      return this.fallbacks.get(state);
    }

    read(clip) {
      const file = clip?.file;
      if (typeof file !== "string" || !/^[a-z0-9_-]+\.wav$/i.test(file)) return Promise.resolve(null);
      if (!this.files.has(file)) {
        const decoded = fetch("/static/audio/" + file)
          .then(r => r.ok ? r.arrayBuffer() : null)
          .then(data => data && this.ctx.decodeAudioData(data))
          .catch(() => null);
        this.files.set(file, decoded);
      }
      return this.files.get(file);
    }

    engine(key) {
      if (!this.engines.has(key)) {
        const prepared = this.manifest.then(async manifest => {
          const profile = manifest?.profiles?.[key] ?? {};
          for (const state of ["int_ambient", "int_on_throttle"]) {
            const clips = (profile[state] ?? []).filter(isOnboard);
            const buffers = await Promise.all(clips.map(clip => this.read(clip)));
            const segments = buffers.filter(Boolean).map(buffer => onboardSegment(buffer, state === "int_ambient")).filter(Boolean);
            if (segments.length) return engineLoop(this.ctx, segments);
          }
          return null;
        }).catch(() => null);
        this.engines.set(key, prepared);
      }
      return this.engines.get(key);
    }

    request(key, state, id) {
      const signature = key + ":" + state + ":" + id;
      return this.manifest.then(async manifest => {
        const entries = key === "shared" ? [manifest?.events?.[state]] : manifest?.profiles?.[key]?.[state];
        if (!Array.isArray(entries) || !entries.length) return null;
        const clips = key === "shared" ? entries.filter(isOnboard) : entries;
        if (!clips.length) return null;
        const first = variation(id + state, clips.length);
        for (let i = 0; i < clips.length; i++) {
          const buffer = await this.read(clips[(first + i) % clips.length]);
          if (buffer) {
            this.ready.set(signature, buffer);
            return buffer;
          }
        }
        return null;
      }).catch(() => null);
    }

    event(key, state, id) {
      this.request(key, state, id);
      return this.ready.get(key + ":" + state + ":" + id) || (state === "ext_flyby" ? null : this.fallback(state));
    }
  }

  class AudioLoop {
    constructor(samples, key, state, id, bus) {
      this.ctx = samples.ctx;
      this.bus = bus;
      this.rate = 1;
      this.cockpit = state === "int_ambient";
      this.id = id;
      this.parts = new Set();
      this.closed = false;
      if (state === "ev_whine") this.swap(samples.fallback(state), false);
      const recording = this.cockpit ? samples.engine(key) : samples.request(key, state, id);
      // A nearby car can still use its onboard recording if no exterior clip is available.
      const playable = state === "ext_chase"
        ? recording.then(buffer => buffer || samples.engine(key))
        : recording;
      playable.then(buffer => {
        if (buffer && !this.closed) this.swap(buffer, true);
      });
    }

    swap(buffer, blend) {
      const now = this.ctx.currentTime;
      for (const part of this.parts) this.stopPart(part, now, 0.2);
      const source = this.ctx.createBufferSource(), gain = this.ctx.createGain();
      source.buffer = buffer;
      source.loop = true;
      source.playbackRate.value = this.rate;
      gain.gain.value = blend ? 0 : 1;
      source.connect(gain).connect(this.bus);
      const part = { source, gain, recording: blend, stopping: false };
      this.parts.add(part);
      source.onended = () => {
        source.disconnect();
        gain.disconnect();
        this.parts.delete(part);
      };
      const offset = this.cockpit ? buffer.duration * variation(this.id, 997) / 997 : 0;
      source.start(now, offset);
      if (blend) target(gain.gain, 1, now, 0.045);
    }

    stopPart(part, now, fade) {
      if (part.stopping) return;
      part.stopping = true;
      target(part.gain.gain, 0, now, fade / 5);
      part.source.stop(now + fade);
    }

    pitch(rate, now) {
      this.rate = this.cockpit ? clamp(1 + (rate - 1) * 0.68, 0.60, 1.20) : rate;
      for (const part of this.parts) {
        target(part.source.playbackRate, this.rate, now, this.cockpit ? 0.10 : 0.065);
      }
    }

    stop(now) {
      this.closed = true;
      for (const part of this.parts) this.stopPart(part, now, 0.18);
    }
  }

  function engineLoad(car) {
    const braking = clamp((car.decel || 0) / 13, 0, 1);
    return clamp(car.throttle ?? (1 - braking), 0, 1) * (1 - braking);
  }

  function pitLimited(car) {
    const phase = car?.pit_phase;
    return Boolean(phase && phase !== "race" && phase !== "merge" && (phase !== "entry" || car.v * 3.6 <= 61));
  }

  const carName = car => `#${car.number} ${car.model}`;

  function raceCalls(focus, neighbors, track, state) {
    const calls = [];
    const position = focus.visualY ?? focus.y;
    const { length, segments } = track;
    const wrap = distance => ((distance % length) + length) % length;
    const sector = y => segments.find(s => wrap(y) >= s.start && wrap(y) < s.end);
    const call = (kind, key, text, emitter = null) => ({ kind, key, text, emitter });

    if (state.suspension_remaining > 0) {
      return [call("red", "red", "Red flag · Race suspended")];
    }
    if (state.fcy_remaining > 0) {
      return [call("fcy", "fcy", "Full course yellow · 80 km/h")];
    }
    for (const zone of [...(state.wreck_yellows ?? []), ...(state.local_yellows ?? [])]) {
      const distance = signedDistance(zone.y - position, length);
      if (distance >= -(zone.downstream ?? 75) && distance <= (zone.upstream ?? 140)) {
        const origin = neighbors.find(item => item.car.id === zone.car_id);
        const emitter = origin ?? { d: Math.abs(distance), pan: 0, station: zone.y };
        const corner = sector(zone.y)?.name;
        calls.push({
          ...call("yellow", `yellow:${zone.car_id ?? Math.round(zone.y / 50)}`,
            `Yellow flag · ${corner ?? "Caution ahead"}`, emitter), corner,
        });
        break;
      }
    }

    const racers = [{ car: focus, d: 0, ds: 0, dv: 0, pan: 0 }, ...neighbors];
    for (const emitter of racers) {
      const { car } = emitter;
      if (car.pit_phase === "entry" || car.pit_armed && car.pit_phase === "race"
        && wrap(track.pit.entry - car.y) <= 350) {
        calls.push(call("box", `box:${car.id}:${car.pit_stops}`, `${carName(car)} · Box, box`, emitter));
      }
      const problem = { PUNCTURE: ["puncture", "Puncture"], HYBRID_RESET: ["reset", "Power cycle"],
        BRAKE_FADE: ["problem", "Brake trouble"] }[car.problem];
      if (problem) {
        const [cue, label] = problem;
        calls.push({ ...call("problem", `problem:${car.id}:${cue}`, `${carName(car)} · ${label}`, emitter),
          cue, problem: car.problem });
      }
      if (car.spin_remaining > 0 || car.rejoin_state) {
        calls.push(call("incident", `incident:${car.id}`, `${carName(car)} · Recovering`, emitter));
      }
      if (car.pit_phase === "race" && ["PUSH", "SAVE"].includes(car.pace_mode)) {
        const cue = car.pace_mode.toLowerCase();
        calls.push({ ...call("pace", `pace:${car.id}:${cue}`, `${carName(car)} · ${car.pace_mode}`, emitter), cue });
      }
    }

    if (!focus.pit_phase || focus.pit_phase === "race") {
      for (const item of neighbors) {
        const { car, ds, d, dv } = item;
        if (car.pit_phase && car.pit_phase !== "race") continue;
        const alongside = Math.abs(ds) <= 9 && Math.abs(car.x - focus.x) >= 0.25;
        if (d > 110 || (!alongside && Math.abs(ds) <= 9)) continue;
        const side = car.x > focus.x ? "right" : "left";
        const closing = ds * dv < 0 && Math.abs(dv) >= 2;
        if (!alongside && !closing) continue;
        const lapped = closing && car.class === focus.class &&
          Math.sign(ds) * (car.gap - focus.gap) > length - 110;
        const place = alongside ? `alongside ${side}` : ds < 0 ? "closing from behind" : "ahead";
        if (lapped) {
          const yielding = ds < 0 ? focus : car;
          const passing = ds < 0 ? car : focus;
          calls.push(call("blue", `blue:${yielding.id}:${passing.id}`,
            `Blue flag advisory · ${carName(yielding)} · ${carName(passing)} lapping`, item));
        } else {
          calls.push(call("traffic", `traffic:${car.id}:${place}`, `${carName(car)} · ${place}`, item));
        }
      }
      const corner = segments.find(s => s.kind === "CORNER" && wrap(s.start - position) <= 135);
      if (corner) calls.push(call("corner", `corner:${corner.start}`, `${corner.name} ahead`));
    }
    return calls;
  }

  const RADIO_PRIORITY = { red: 0, fcy: 1, yellow: 2, blue: 3, problem: 4, incident: 5, box: 6,
    traffic: 7, corner: 8, pace: 9 };

  function matchesRadioCar(clip, car) {
    if (!clip.number && !clip.make) return true;
    return Boolean(car && car.class === "HY" && (!clip.number || car.number === clip.number) &&
      (!clip.make || make(car) === clip.make));
  }

  class TeamRadio {
    constructor(root, ensureSound) {
      this.button = root.querySelector("#radio-toggle");
      this.readout = root.querySelector("#radio-readout");
      this.link = root.querySelector("#radio-source");
      this.enabled = true;
      this.recordings = new Map();
      this.lastCalls = new Map();
      this.lastClips = new Map();
      this.test = root.querySelector("#radio-test");
      this.testClips = root.querySelector("#radio-test-clips");
      this.testFilter = root.querySelector("#radio-test-filter");
      this.testPosition = root.querySelector("#radio-test-position");
      this.testStatus = root.querySelector("#radio-test-status");
      this.testSource = root.querySelector("#radio-test-source");
      this.testRequest = 0;
      this.test.addEventListener("toggle", () => {
        if (this.test.open) this.showTestClips(ensureSound);
        else this.stopPreview();
      });
      this.testFilter.oninput = () => this.showTestClips(ensureSound);
      root.querySelector("#radio-test-stop").onclick = () => this.stopPreview();
      this.button.onclick = () => {
        this.enabled = !this.enabled;
        this.button.textContent = this.enabled ? "Radio ON" : "Radio OFF";
        this.button.setAttribute("aria-pressed", String(this.enabled));
        if (!this.enabled) this.clear();
      };
    }

    clips() {
      this.catalog ??= fetch("/static/audio/radio_manifest.json")
        .then(response => response.ok ? response.json() : {})
        .then(({ clips = [] }) => clips)
        .catch(() => []);
      return this.catalog;
    }

    async showTestClips(ensureSound) {
      if (!this.catalog) this.testClips.textContent = "Loading clips…";
      const clips = await this.clips();
      const words = this.testFilter.value.toLowerCase().trim().split(/\s+/);
      const names = { box: "Box, box", traffic: "Traffic", yellow: "Local yellow" };
      const buttons = [];
      for (const clip of clips) {
        const number = clip.number ? ` #${clip.number}` : "";
        const title = `${clip.label ?? names[clip.kind] ?? clip.kind} · ${clip.year}${number}`;
        const search = `${title} ${clip.team ?? ""} ${clip.kind}`.toLowerCase();
        if (!words.every(word => search.includes(word))) continue;
        const button = document.createElement("button");
        button.type = "button";
        button.textContent = title;
        button.title = clip.team ?? "Le Mans team radio";
        button.onclick = () => this.preview(clip, title, ensureSound);
        buttons.push(button);
      }
      this.testClips.replaceChildren(...(buttons.length ? buttons : [clips.length ? "No matching clips" : "Archive unavailable"]));
    }

    stopPreview() {
      this.testRequest++;
      if (this.ctx) this.stop(this.ctx.currentTime, "previewVoice");
      this.testStatus.textContent = "";
      this.testSource.hidden = true;
    }

    sourceURL(clip) {
      return `https://www.youtube.com/watch?v=${clip.video}&t=${Math.floor(clip.start)}s`;
    }

    squelch(now, distance = 0, pan = 0) {
      const ctx = this.ctx;
      if (!this.squelchBuffer) {
        const buffer = ctx.createBuffer(1, Math.ceil(ctx.sampleRate * 0.038), ctx.sampleRate);
        const samples = buffer.getChannelData(0);
        for (let i = 0; i < samples.length; i++) {
          const t = i / samples.length;
          samples[i] = (2 * Math.random() - 1) * Math.min(t / 0.085, 1) * (1 - t) ** 3;
        }
        this.squelchBuffer = buffer;
      }
      const source = ctx.createBufferSource(), filter = ctx.createBiquadFilter();
      const gain = ctx.createGain(), stereo = ctx.createStereoPanner();
      source.buffer = this.squelchBuffer;
      filter.type = "bandpass";
      filter.frequency.value = 1650;
      filter.Q.value = 1.1;
      gain.gain.value = 0.12 * this.level(distance) / RADIO_GAIN;
      stereo.pan.value = pan;
      source.connect(filter).connect(gain).connect(stereo).connect(this.bus);
      source.onended = () => {
        source.disconnect();
        filter.disconnect();
        gain.disconnect();
        stereo.disconnect();
      };
      source.start(now);
    }

    async preview(clip, title, ensureSound) {
      this.stopPreview();
      const request = this.testRequest;
      this.testStatus.textContent = "Loading recording…";
      const soundReady = await ensureSound();
      if (request !== this.testRequest) return;
      if (!soundReady) {
        this.testStatus.textContent = "Audio unavailable";
        return;
      }
      const buffer = await this.samples.read(clip);
      if (request !== this.testRequest) return;
      if (!buffer) {
        this.testStatus.textContent = "Recording unavailable. Run harvest_wec_radio.py and refresh.";
        return;
      }
      const positions = {
        center: { d: 0, pan: 0 }, left: { d: 25, pan: -0.75 },
        right: { d: 25, pan: 0.75 }, edge: { d: 180, pan: 0.75 },
      };
      const now = this.ctx.currentTime;
      this.stop(now);
      this.link.hidden = true;
      this.testStatus.textContent = title;
      this.testSource.href = this.sourceURL(clip);
      this.testSource.hidden = false;
      this.start({ ...clip, buffer }, positions[this.testPosition.value], now, "previewVoice");
    }

    prepare(samples, bus) {
      this.ctx = samples.ctx;
      this.bus = bus;
      this.samples = samples;
      this.clips().then(clips => {
        this.liveCatalog = clips;
        const fcy = clips.find(clip => clip.kind === "fcy");
        if (fcy) this.readRecording(fcy);
      });
    }

    readRecording(clip) {
      if (!this.recordings.has(clip.file)) {
        const recording = {};
        this.recordings.set(clip.file, recording);
        this.samples.read(clip).then(buffer => {
          recording.buffer = buffer;
          recording.missing = !buffer;
        });
      }
      return this.recordings.get(clip.file).buffer;
    }

    stop(now, slot = "voice") {
      if (!this[slot]) return;
      const { source, gain } = this[slot];
      target(gain.gain, 0, now, 0.055);
      source.stop(now + 0.24);
      this[slot] = null;
    }

    clear() {
      if (this.ctx) this.stop(this.ctx.currentTime);
      this.lastCalls.clear();
      this.lastClips.clear();
      this.displayUntil = 0;
      this.nextClip = 0;
      if (this.readout.textContent) this.readout.textContent = "";
      this.link.hidden = true;
    }

    start(clip, item, now, slot = "voice") {
      const source = this.ctx.createBufferSource();
      const gain = this.ctx.createGain();
      const stereo = this.ctx.createStereoPanner();
      source.buffer = clip.buffer;
      gain.gain.value = 0;
      stereo.pan.value = item.pan;
      source.connect(stereo).connect(gain).connect(this.bus);
      const voice = { source, gain, stereo, carId: item.car?.id, station: item.station, pan: item.pan,
        raceControl: slot === "voice" && clip.kind === "fcy" };
      this[slot] = voice;
      source.onended = () => {
        source.disconnect();
        stereo.disconnect();
        gain.disconnect();
        if (this[slot] === voice) this[slot] = null;
      };
      target(gain.gain, this.level(item.d), now);
      this.squelch(now, item.d, item.pan);
      source.start(now + 0.036);
      if (slot === "previewVoice") return;
      this.lastClips.set(clip.file, now);
      this.nextClip = now + clip.buffer.duration + 3.5;
      this.link.href = this.sourceURL(clip);
      this.link.textContent = `Radio archive · ${clip.year}${clip.number ? ` #${clip.number}` : ""} ${clip.team ?? "FIA WEC"}`;
      this.link.hidden = false;
    }

    level(distance) {
      return RADIO_GAIN * (attenuation(distance) / 0.62) ** 0.60;
    }

    announceFCY(now) {
      if (this.fcyAnnounced) return;
      const clip = this.liveCatalog?.find(clip => clip.kind === "fcy");
      const buffer = clip && this.readRecording(clip);
      if (!buffer) return;
      this.fcyAnnounced = true;
      this.stop(now);
      if (this.previewVoice) this.stopPreview();
      this.start({ ...clip, buffer }, { d: 0, pan: 0 }, now);
    }

    playLiveClip(calls, racers, now) {
      const current = calls[0];
      if (!current || !this.liveCatalog) return;
      const candidates = [];
      for (const clip of this.liveCatalog) {
        const last = this.lastClips.get(clip.file) ?? -Infinity;
        if (now - last <= 55 || this.recordings.get(clip.file)?.missing) continue;
        const call = calls.find(item => item.kind === current.kind &&
          (clip.kind === item.kind || clip.kind === item.cue) &&
          (!clip.corner || clip.corner === item.corner) &&
          (!clip.problem || clip.problem === item.problem) &&
          matchesRadioCar(clip, item.kind === "yellow" ? racers[0].car : item.emitter?.car));
        let emitter = call && clip.kind === "yellow" && clip.number ? racers[0] : call?.emitter;
        if (clip.kind === "traffic" && clip.trafficNumber) {
          if (RADIO_PRIORITY[current.kind] < RADIO_PRIORITY.traffic) continue;
          emitter = racers.find(item => matchesRadioCar(clip, item.car) && racers.some(other =>
            other.car.class === "HY" && other.car.number === clip.trafficNumber &&
            other.ds - item.ds >= -9 && other.ds - item.ds <= 65));
        }
        if (!emitter || emitter.d >= HORIZON) continue;
        candidates.push({ clip, last, emitter });
      }
      candidates.sort((a, b) => a.last - b.last || Number(Boolean(b.clip.number)) - Number(Boolean(a.clip.number))
        || a.emitter.d - b.emitter.d);
      if (!candidates.length) return;
      const { clip, emitter } = candidates[0];
      const buffer = this.readRecording(clip);
      if (buffer) this.start({ ...clip, buffer }, emitter, now);
    }

    update(focus, neighbors, track, state, now) {
      if (this.generation !== state.generation || !(state.fcy_remaining > 0)) this.fcyAnnounced = false;
      this.generation = state.generation;
      if (!this.enabled || state.paused || state.time <= 0) {
        this.clear();
        return;
      }
      this.link.hidden = !this.voice;
      if (this.voice && !this.voice.raceControl) {
        const { carId, gain, stereo, station, pan } = this.voice;
        const item = carId === focus.id ? { d: 0, pan: 0 } : neighbors.find(n => n.car.id === carId);
        const distance = item?.d ?? (station === undefined ? HORIZON
          : Math.abs(signedDistance(station - (focus.visualY ?? focus.y), track.length)));
        target(gain.gain, this.level(distance), now);
        target(stereo.pan, item?.pan ?? pan, now);
      }
      const calls = raceCalls(focus, neighbors, track, state);
      calls.sort((a, b) => RADIO_PRIORITY[a.kind] - RADIO_PRIORITY[b.kind]);
      if (now >= (this.displayUntil ?? 0) && this.readout.textContent) this.readout.textContent = "";
      const next = calls.find(call => now - (this.lastCalls.get(call.key) ?? -Infinity) > 24);
      const show = next && (now >= (this.displayUntil ?? 0) || RADIO_PRIORITY[next.kind] < this.displayPriority);
      if (show) {
        this.readout.textContent = next.text;
        this.displayPriority = RADIO_PRIORITY[next.kind];
        this.displayUntil = now + 3.5;
        this.lastCalls.set(next.key, now);
      }
      if (calls[0]?.kind === "fcy") {
        this.announceFCY(now);
        return;
      }
      if (this.voice || this.previewVoice || now < (this.nextClip ?? 0) || state.suspension_remaining > 0) return;

      const racers = [{ car: focus, d: 0, ds: 0, pan: 0 }, ...neighbors];
      this.playLiveClip(calls, racers, now);
    }
  }

  class RaceAudio {
    constructor(root) {
      this.toggle = root.querySelector("#audio-toggle");
      this.volume = root.querySelector("#audio-volume");
      this.selector = root.querySelector("#audio-focus");
      this.readout = root.querySelector("#audio-readout");
      this.radio = new TeamRadio(root, async () => {
        if (!this.enabled) await this.setSound(true);
        return this.enabled && this.ctx?.state === "running";
      });
      this.toggle.onclick = () => this.setSound(!this.enabled);
      this.volume.oninput = () => this.applyVolume();
      this.drives = new Map();
      this.slots = Array.from({ length: 4 }, () => ({}));
      this.passes = new Map();
      this.enabled = false;
      this.generation = null;
    }

    get volumeValue() {
      return Number(this.volume.value);
    }

    applyVolume() {
      if (this.ctx) target(this.master.gain, this.enabled ? this.volumeValue : 0, this.ctx.currentTime, 0.045);
    }

    async setSound(enabled) {
      this.toggle.disabled = true;
      try {
        if (enabled) {
          clearTimeout(this.suspendTimer);
          if (!this.ctx) {
            const Context = window.AudioContext || window.webkitAudioContext;
            if (!Context) throw new Error("Web Audio unavailable");
            this.ctx = new Context();
            this.master = this.ctx.createGain();
            this.master.gain.value = 0;
            const compressor = this.ctx.createDynamicsCompressor();
            compressor.threshold.value = -14;
            compressor.ratio.value = 3;
            this.master.connect(compressor).connect(this.ctx.destination);
            this.exterior = this.ctx.createGain();
            this.exterior.gain.value = COCKPIT_EXTERIOR_GAIN;
            this.exterior.connect(this.master);
            this.samples = new Samples(this.ctx);
            this.radio.prepare(this.samples, this.master);
            for (const event of ["ev_whine", "ice_bump_start", "pit_limiter", "gear_grind_fault"]) {
              this.samples.request("shared", event, "shared");
            }
          }
          await this.ctx.resume();
        }
        this.enabled = enabled;
        this.applyVolume();
        if (!enabled) {
          this.radio.stopPreview();
          this.releaseAll(this.ctx.currentTime);
          this.suspendTimer = setTimeout(() => {
            if (!this.enabled) this.ctx.suspend().catch(() => {});
          }, 380);
        }
        this.toggle.textContent = enabled ? "Sound ON" : "Sound OFF";
        this.toggle.setAttribute("aria-pressed", String(enabled));
      } catch {
        this.toggle.textContent = "Sound unavailable";
      } finally {
        this.toggle.disabled = false;
      }
    }

    updateSelector(cars) {
      const active = cars.filter(car => !car.dnf).sort((a, b) => rosterOrder.compare(a.id, b.id));
      const roster = active.map(car => car.id).join("|");
      if (roster === this.roster) return;
      this.roster = roster;
      const selected = this.selector.value;
      this.selector.replaceChildren(new Option("P1 overall", ""));
      for (const car of active) this.selector.add(new Option("#" + car.number + " " + car.model, car.id));
      if (active.some(car => car.id === selected)) this.selector.value = selected;
    }

    updateDrives(cars, play) {
      const active = new Set();
      for (const car of cars) {
        if (car.dnf) continue;
        active.add(car.id);
        const old = this.drives.get(car.id);
        const values = gearbox(car.v, car.class, old?.gear ?? 0);
        const hybrid = car.class === "HY" && HYBRIDS.has(make(car));
        const leaving = car.pit_phase === "exit" || car.pit_phase === "merge";
        const ev = hybrid && (leaving || old?.ev) && car.v * 3.6 < 65;
        this.drives.set(car.id, { ...values, ev,
          upshift: play && old && values.gear > old.gear,
          bump: play && old?.ev && !ev && car.v * 3.6 >= 65,
          fault: play && old && (old.problem !== car.problem && ["HYBRID_RESET", "BRAKE_FADE"].includes(car.problem)
            || !old.repair && car.repair_pending),
          problem: car.problem, repair: car.repair_pending });
      }
      for (const id of this.drives.keys()) {
        if (!active.has(id)) this.drives.delete(id);
      }
    }

    releaseOnboard(now) {
      if (!this.onboard) return;
      const voice = this.onboard;
      target(voice.presence.gain, 0, now, 0.035);
      for (const { loop } of Object.values(voice.channels)) loop.stop(now);
      setTimeout(() => {
        voice.presence.disconnect();
        voice.cut.disconnect();
        voice.cabin.disconnect();
      }, 240);
      this.onboard = null;
    }

    releaseSlot(slot, now) {
      if (!slot.carId) return;
      slot.engine.loop.stop(now);
      target(slot.gain.gain, 0, now, 0.035);
      const retiredGain = slot.gain;
      setTimeout(() => retiredGain.disconnect(), 220);
      slot.carId = null;
    }

    releaseAll(now) {
      this.releaseOnboard(now);
      this.radio.clear();
      for (const slot of this.slots) this.releaseSlot(slot, now);
      this.passes.clear();
      this.listener = null;
    }

    channel(bus, key, state, id) {
      const gain = this.ctx.createGain();
      gain.gain.value = 0;
      gain.connect(bus);
      return { gain, loop: new AudioLoop(this.samples, key, state, id, gain) };
    }

    onboardVoice(car, now) {
      if (this.onboard?.id === car.id) return this.onboard;
      this.releaseOnboard(now);
      const presence = this.ctx.createGain(), cut = this.ctx.createGain();
      const chassis = this.ctx.createBiquadFilter(), cabin = this.ctx.createBiquadFilter();
      const trim = this.ctx.createBiquadFilter();
      trim.type = "highshelf";
      trim.frequency.value = 1150;
      trim.gain.value = -5;
      chassis.type = "lowshelf";
      chassis.frequency.value = 330;
      chassis.gain.value = 3;
      cabin.type = "lowpass";
      cabin.frequency.value = 2000;
      cabin.Q.value = 0.55;
      presence.gain.value = 0;
      presence.connect(cut).connect(chassis).connect(trim).connect(cabin).connect(this.master);

      const voice = { id: car.id, presence, cut, cabin, channels: {},
        lastCut: -Infinity, load: null, mixedAt: now };
      this.onboard = voice;
      return voice;
    }

    blendOnboard(car, drive, paused, now) {
      const voice = this.onboardVoice(car, now);
      const limited = pitLimited(car);
      const state = drive.ev ? "ev_whine" : car.pit_phase === "service" ? "service" : limited ? "pit_limiter" : "drive";
      const load = engineLoad(car);
      const dt = now - voice.mixedAt;
      voice.mixedAt = now;
      voice.load = voice.load === null ? load : voice.load + (load - voice.load) * (1 - Math.exp(-dt / 0.15));
      const demand = voice.load;
      const roadSpeed = clamp(car.v / 85, 0, 1);
      target(voice.cabin.frequency, 850 + 1150 * roadSpeed + 1150 * demand, now, 0.11);
      // Keep the same recorded engine running when throttle drops to zero.
      const channels = {
        int_ambient: state === "drive" ? 0.64 + 0.36 * demand : state === "pit_limiter" ? 0.45 : 0,
        pit_limiter: state === "pit_limiter" ? (car.v < 0.3 ? 0.18 : 0.48) : 0,
        ev_whine: state === "ev_whine" ? 0.8 : 0,
      };
      for (const [name, weight] of Object.entries(channels)) {
        const shared = name === "pit_limiter" || name === "ev_whine";
        if (weight && !voice.channels[name]) {
          voice.channels[name] = this.channel(voice.presence, shared ? "shared" : profile(car),
                                              name, shared ? "shared" : car.id);
        }
        const channel = voice.channels[name];
        if (!channel) continue;
        target(channel.gain.gain, weight, now, 0.08);
        const rate = name === "ev_whine" ? 0.50 + 0.88 * clamp(car.v * 3.6 / 65, 0, 1)
          : name === "pit_limiter" ? 0.42 + 0.60 * clamp(car.v * 3.6 / 60, 0, 1)
            : drive.rpm / 7100;
        channel.loop.pitch(rate, now);
      }
      target(voice.presence.gain, paused ? 0 : 0.72, now, 0.065);
      if (state === "drive" && drive.upshift && !drive.bump && now - voice.lastCut > 0.22) {
        voice.lastCut = now;
        const gain = voice.cut.gain;
        gain.cancelScheduledValues(now);
        gain.setValueAtTime(1, now);
        gain.linearRampToValueAtTime(0.68, now + 0.012);
        gain.linearRampToValueAtTime(1, now + 0.060);
      }
      if (drive.bump) this.oneShot("shared", "ice_bump_start", "shared", 0.58);
      if (drive.fault) this.oneShot("shared", "gear_grind_fault", "shared", 0.45);
    }

    oneShot(key, state, id, volume, pan = 0, rate = 1) {
      const buffer = this.samples.event(key, state, id);
      if (!buffer) return;
      const ctx = this.ctx, now = ctx.currentTime;
      const source = ctx.createBufferSource(), gain = ctx.createGain(), stereo = ctx.createStereoPanner();
      source.buffer = buffer;
      source.playbackRate.value = rate;
      if (state === "ext_flyby") source.playbackRate.linearRampToValueAtTime(rate * 0.80, now + 0.55);
      gain.gain.value = volume;
      stereo.pan.value = pan;
      source.connect(gain).connect(stereo).connect(state === "ext_flyby" ? this.exterior : (this.onboard?.cabin || this.master));
      source.onended = () => { source.disconnect(); gain.disconnect(); stereo.disconnect(); };
      source.start(now);
    }

    openSlot(slot, car) {
      const ctx = this.ctx;
      const gain = ctx.createGain(), filter = ctx.createBiquadFilter(), stereo = ctx.createStereoPanner();
      gain.gain.value = 0;
      filter.type = "lowpass";
      filter.frequency.value = 4000;
      filter.Q.value = 0.4;
      filter.connect(stereo).connect(gain).connect(this.exterior);
      const key = profile(car);
      const engine = this.channel(filter, key, "ext_chase", car.id);
      Object.assign(slot, { carId: car.id, filter, stereo, gain, absentSince: null, engine });
      this.samples.request(profile(car), "ext_flyby", car.id);
    }

    spatialize(neighbors, now) {
      const byId = new Map(neighbors.map(item => [item.car.id, item]));
      for (const slot of this.slots) {
        if (!slot.carId) continue;
        if (byId.has(slot.carId)) slot.absentSince = null;
        else {
          slot.absentSince ??= now;
          target(slot.gain.gain, 0, now, 0.12);
          if (now - slot.absentSince >= 0.52) this.releaseSlot(slot, now);
        }
      }
      for (const item of neighbors) {
        const { car, ds, d, pan, dv } = item;
        let slot = this.slots.find(candidate => candidate.carId === car.id);
        if (!slot) {
          slot = this.slots.find(candidate => !candidate.carId);
          if (slot) this.openSlot(slot, car);
        }
        const doppler = clamp(1 - dv * Math.tanh(ds / 12) / 343, 0.70, 1.30);
        const drive = this.drives.get(car.id), ice = !drive.ev && car.pit_phase !== "service";
        if (slot) {
          target(slot.gain.gain, attenuation(d), now, 0.12);
          target(slot.stereo.pan, pan, now);
          target(slot.filter.frequency, ds > 0 ? 2200 : 6500, now);
          const demand = engineLoad(car), pitch = drive.rpm / 7100 * doppler;
          target(slot.engine.gain.gain, ice ? 0.55 + 0.35 * demand : 0, now);
          slot.engine.loop.pitch(pitch, now);
        }
        const previous = this.passes.get(car.id);
        const side = ds === 0 ? previous?.side : Math.sign(ds);
        let last = previous?.last ?? -Infinity;
        if (ice && previous?.side && side && side !== previous.side && Math.abs(dv) > 12 && now - last > 0.7) {
          this.oneShot(profile(car), "ext_flyby", car.id, Math.min(0.55, 0.18 + attenuation(d)), pan, doppler);
          last = now;
        }
        this.passes.set(car.id, { side, last });
      }
      for (const id of this.passes.keys()) {
        if (!byId.has(id)) this.passes.delete(id);
      }
      return this.slots.filter(slot => byId.has(slot.carId) && slot.engine.loop.parts.size).length;
    }

    update(cars, leader, track, state) {
      if (!track || !state) {
        if (this.ctx && this.enabled) this.releaseAll(this.ctx.currentTime);
        return;
      }
      if (this.generation !== state.generation) {
        if (this.ctx) this.releaseAll(this.ctx.currentTime);
        this.drives.clear();
        this.generation = state.generation;
      }
      const roster = state.cars ?? cars;
      if (roster !== this.rosterFrame) {
        this.updateSelector(roster);
        this.rosterFrame = roster;
      }
      const focus = cars.find(car => car.id === this.selector.value && !car.dnf) || leader;
      const paused = state.paused && state.time > 0;
      const play = this.enabled && this.ctx?.state === "running" && !paused;
      this.updateDrives(cars, play);
      let count = 0;
      const drive = focus && this.drives.get(focus.id);
      if (this.enabled && this.ctx?.state === "running") {
        const now = this.ctx.currentTime;
        if (drive) {
          if (this.listener !== focus.id) {
            this.passes.clear();
            if (!this.radio.voice?.raceControl) this.radio.stop(now);
            this.listener = focus.id;
          }
          this.blendOnboard(focus, drive, paused, now);
          const neighbors = play ? nearbyCars(cars, focus, track.length, Infinity) : [];
          count = this.spatialize(neighbors.slice(0, this.slots.length), now);
          this.radio.update(focus, neighbors, track, state, now);
        } else this.releaseAll(now);
      }
      const rpm = drive ? Math.round(drive.rpm / 10) * 10 : 0;
      const mode = focus?.rejoin_state === "reversing" ? "R"
        : drive?.ev ? "EV" : pitLimited(focus) ? "Pit limiter" : `G${(drive?.gear ?? 0) + 1}`;
      const text = drive ? `Onboard #${focus.number} ${make(focus)} · ${mode} @ ${rpm.toLocaleString()} RPM · ${count} nearby within ${HORIZON} m`
        : "Onboard — · Proximity 0";
      if (this.readout.textContent !== text) this.readout.textContent = text;
    }
  }

  globalThis.WECAudio = { RaceAudio, attenuation, nearbyCars, gearbox, signedDistance };
})();
