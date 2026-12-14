"use strict";

(() => {
  const HORIZON = 140;
  const COCKPIT_EXTERIOR_GAIN = 0.36;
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
  const TIMBRES = {
    toyota_v6: [110, 0.67], bmw_v8: [131, 0.62], ferrari_v6: [123, 0.78],
    cadillac_v8: [100, 0.48], alpine_v6: [115, 0.73], peugeot_v6: [104, 0.64],
    aston_v12: [166, 0.82], generic_gt3: [96, 0.59], porsche_v8: [126, 0.57], genesis_v8: [120, 0.63],
    porsche_gt3: [134, 0.74, 3], ferrari_gt3: [120, 0.68, 3], ford_gt3: [112, 0.56],
    corvette_gt3: [126, 0.68], lexus_gt3: [112, 0.59], aston_gt3: [104, 0.55],
    mclaren_gt3: [121, 0.58], bmw_gt3: [112, 0.54, 3], mercedes_gt3: [104, 0.51],
    lamborghini_gt3: [140, 0.76, 5],
  };
  const clamp = (value, low, high) => Math.max(low, Math.min(value, high));
  const target = (param, value, time, ease = 0.08) => param.setTargetAtTime(value, time, ease);
  const signedDistance = (delta, length) => ((delta + length / 2) % length + length) % length - length / 2;

  function attenuation(distance) {
    if (distance >= HORIZON) return 0;
    const edge = distance <= 105 ? 1 : 0.5 * (1 + Math.cos(Math.PI * (distance - 105) / 35));
    return 0.55 * edge * (12 / (12 + distance)) ** 1.15;
  }

  function nearbyCars(cars, focus, length) {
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
    return neighbors.sort((a, b) => a.d - b.d || a.car.id.localeCompare(b.car.id)).slice(0, 4);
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

  function steadyOnboardLoop(ctx, buffer) {
    // A harvested lap can contain its own gear changes and brake squeal.
    // Loop the most stable 400 ms and let the simulation control the revs.
    const rate = buffer.sampleRate, frameSize = Math.round(0.05 * rate), span = 8;
    const input = buffer.getChannelData(0);
    const frames = [];
    for (let begin = 0; begin + frameSize <= input.length; begin += frameSize) {
      let power = 0, difference = 0;
      for (let i = begin + 1; i < begin + frameSize; i++) {
        power += input[i] ** 2;
        difference += (input[i] - input[i - 1]) ** 2;
      }
      frames.push({ rms: Math.sqrt(power / (frameSize - 1)), brightness: Math.sqrt(difference / Math.max(power, 1e-12)) });
    }
    const floor = Math.max(0.018, 0.24 * Math.max(...frames.map(frame => frame.rms)));
    let best = -1, bestScore = Infinity;
    for (let i = 0; i + span <= frames.length; i++) {
      const window = frames.slice(i, i + span);
      const levels = window.map(frame => frame.rms), tones = window.map(frame => frame.brightness);
      const quietest = Math.min(...levels);
      const level = quietest / Math.max(...levels), tone = Math.min(...tones) / Math.max(...tones);
      if (quietest < floor || level < 0.65 || tone < 0.79) continue;
      const score = (1 - level) + 2 * (1 - tone);
      if (score < bestScore) {
        best = i;
        bestScore = score;
      }
    }
    if (best < 0) return null;
    const start = best * frameSize, end = start + span * frameSize, fade = Math.round(0.025 * rate);
    const loop = ctx.createBuffer(buffer.numberOfChannels, end - start - fade, rate);
    for (let channel = 0; channel < buffer.numberOfChannels; channel++) {
      const source = buffer.getChannelData(channel), output = loop.getChannelData(channel);
      const tail = output.length - fade;
      output.set(source.subarray(start + fade, end - fade));
      for (let i = 0; i < fade; i++) {
        const mix = (1 - Math.cos(Math.PI * i / (fade - 1))) / 2;
        output[tail + i] = source[end - fade + i] * (1 - mix) + source[start + i] * mix;
      }
    }
    return loop;
  }

  function synthesize(ctx, key, state, loop) {
    const hz = 22050;
    const ev = state === "ev_whine", limiter = state === "pit_limiter";
    const flyby = state === "ext_flyby", bump = state === "ice_bump_start", grind = state === "gear_grind_fault";
    const duration = loop ? 1 : flyby ? 1.2 : 0.55;
    const buffer = ctx.createBuffer(1, Math.round(hz * duration), hz);
    const samples = buffer.getChannelData(0);
    const [frequency, tone, firingsPerRev] = TIMBRES[key] || TIMBRES.bmw_v8;
    const off = state === "int_off_throttle";
    const road = state === "cabin_road";
    const firingOrder = firingsPerRev ?? (key === "aston_v12" ? 6 : key.endsWith("v6") ? 3 : 4);
    const tau = 2 * Math.PI, sin = Math.sin;
    let seed = 1979, lowNoise = 0;
    for (let i = 0; i < samples.length; i++) {
      const t = i / hz, u = t / duration;
      const phase = tau * (ev ? 680 : limiter ? 105 : frequency) * t;
      let sample;
      if (road) {
        seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
        const noise = seed / 2147483648 - 1;
        lowNoise = 0.88 * lowNoise + 0.12 * noise;
        sample = 0.78 * lowNoise + 0.17 * noise;
        sample *= Math.min(1, 100 * u, 100 * (1 - u));
      } else if (ev) {
        sample = 0.22 * sin(phase) + 0.07 * sin(1.5 * phase) + 0.04 * sin(2 * phase);
        sample *= 0.92 + 0.08 * sin(tau * 6 * t);
      } else if (!loop) {
        seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
        lowNoise = 0.75 * lowNoise + 0.25 * (seed / 2147483648 - 1);
        const envelope = flyby ? Math.exp(-((u - 0.44) ** 2) / 0.018) : Math.exp(-2.5 * u);
        const chirp = tau * (flyby ? frequency * (1.55 * t - 0.40 * t * u) : (70 + 130 * u) * t);
        sample = flyby ? 0.38 * sin(chirp) + 0.17 * sin(chirp * 2) + 0.12 * lowNoise
          : bump ? 0.42 * sin(chirp) + 0.24 * lowNoise + 0.12 * sin(chirp * 3)
            : grind ? 0.42 * lowNoise * (0.55 + 0.45 * sin(tau * 39 * t)) + 0.14 * sin(chirp * 2.7)
              : 0.22 * sin(phase);
        sample *= envelope * Math.min(1, 30 * u, 35 * (1 - u));
      } else {
        const pulse = 0.7 + 0.3 * sin(phase);
        const texture = sin(tau * 29 * t) * sin(tau * 181 * t);
        const combustion = firingOrder * phase + 0.13 * sin(phase);
        sample = 0.15 * sin(phase) + 0.10 * sin(2 * phase) + 0.22 * sin(combustion)
          + 0.12 * tone * sin(2 * combustion) + 0.06 * tone * sin(3 * combustion)
          + (off ? 0.10 : 0.035) * texture * pulse;
        if (off) sample *= 0.78 + 0.06 * sin(tau * 16 * t);
        if (limiter) sample *= 0.40 + 0.60 * (0.5 + 0.5 * sin(tau * 18 * t)) ** 3;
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
      this.manifest = fetch("/static/audio/manifest.json").then(r => r.ok ? r.json() : {}).catch(() => ({}));
    }

    fallback(key, state, loop) {
      const signature = key + ":" + state + ":" + loop;
      if (!this.fallbacks.has(signature)) this.fallbacks.set(signature, synthesize(this.ctx, key, state, loop));
      return this.fallbacks.get(signature);
    }

    request(key, state, id) {
      const signature = key + ":" + state + ":" + id;
      return this.manifest.then(async manifest => {
        const entries = key === "shared" ? [manifest?.events?.[state]] : manifest?.profiles?.[key]?.[state];
        if (!Array.isArray(entries)) return null;
        const clips = state.startsWith("int_") || key === "shared" ? entries.filter(clip =>
          (!clip?.perspective || clip.perspective === "onboard") && ONBOARD_TITLE.test(clip?.title || "")
          && !NON_COCKPIT_TITLE.test(clip?.title || "")) : entries;
        if (!clips.length) return null;
        const first = variation(id + state, clips.length);
        const cockpit = state === "int_on_throttle";
        for (let i = 0; i < clips.length; i++) {
          const file = clips[(first + i) % clips.length]?.file;
          if (typeof file !== "string" || !/^[a-z0-9_-]+\.wav$/i.test(file)) continue;
          const asset = cockpit ? "cockpit:" + file : file;
          if (!this.files.has(asset)) {
            const decoded = fetch("/static/audio/" + file)
              .then(r => r.ok ? r.arrayBuffer() : null)
              .then(data => data && this.ctx.decodeAudioData(data))
              .then(buffer => buffer && cockpit ? steadyOnboardLoop(this.ctx, buffer) : buffer)
              .catch(() => null);
            this.files.set(asset, decoded);
          }
          const buffer = await this.files.get(asset);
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
      return this.ready.get(key + ":" + state + ":" + id) || this.fallback(key, state, false);
    }
  }

  // The cockpit recording rides over a separate continuous combustion bed.
  class AudioLoop {
    constructor(samples, key, state, id, bus) {
      this.ctx = samples.ctx;
      this.bus = bus;
      this.rate = 1;
      this.cockpit = state === "int_on_throttle";
      this.parts = new Set();
      this.closed = false;
      if (!this.cockpit) this.swap(samples.fallback(key, state, true), false);
      // The combustion bed has no baked-in lift or downshift and stays audible under braking.
      if (state === "int_off_throttle" || state === "cabin_road") return;
      samples.request(key, state, id).then(buffer => {
        if (buffer && !this.closed) this.swap(buffer, true);
      });
    }

    swap(buffer, blend) {
      const now = this.ctx.currentTime;
      if (!this.cockpit || !blend) for (const part of this.parts) this.stopPart(part, now, 0.2);
      const source = this.ctx.createBufferSource(), gain = this.ctx.createGain();
      source.buffer = buffer;
      source.loop = true;
      source.playbackRate.value = this.rate;
      gain.gain.value = blend ? 0 : 1;
      source.connect(gain).connect(this.bus);
      let trim = 1;
      if (this.cockpit && blend) {
        const channel = buffer.getChannelData(0);
        let energy = 0;
        for (const value of channel) energy += value ** 2;
        trim = clamp(0.21 / Math.max(0.01, Math.sqrt(energy / channel.length)), 0.45, 1.8);
      }
      const part = { source, gain, recording: blend, trim, stopping: false };
      this.parts.add(part);
      source.onended = () => {
        source.disconnect();
        gain.disconnect();
        this.parts.delete(part);
      };
      source.start(now);
      if (blend && !this.cockpit) target(gain.gain, 1, now, 0.035);
    }

    stopPart(part, now, fade) {
      if (part.stopping) return;
      part.stopping = true;
      target(part.gain.gain, 0, now, fade / 5);
      part.source.stop(now + fade);
    }

    pitch(rate, now, recordingMix = 1) {
      this.rate = rate;
      const blend = this.cockpit && [...this.parts].some(part => part.recording) ? recordingMix : 0;
      for (const part of this.parts) {
        const partRate = this.cockpit && part.recording ? clamp(1 + (rate - 1) * 0.7, 0.68, 1.22) : rate;
        target(part.source.playbackRate, partRate, now, this.cockpit ? 0.10 : 0.065);
        if (this.cockpit) target(part.gain.gain, part.recording ? blend * part.trim : 1 - blend, now, 0.105);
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

  class RaceAudio {
    constructor(root) {
      this.toggle = root.querySelector("#audio-toggle");
      this.volume = root.querySelector("#audio-volume");
      this.selector = root.querySelector("#audio-focus");
      this.readout = root.querySelector("#audio-readout");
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
            for (const event of ["ev_whine", "ice_bump_start", "pit_limiter", "gear_grind_fault"]) {
              this.samples.request("shared", event, "shared");
            }
          }
          await this.ctx.resume();
        }
        this.enabled = enabled;
        this.applyVolume();
        if (!enabled) {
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
      target(voice.whine.gain, 0, now, 0.035);
      target(voice.road.gain.gain, 0, now, 0.035);
      voice.road.loop.stop(now);
      voice.transmission.stop(now + 0.18);
      for (const { loop } of Object.values(voice.channels)) loop.stop(now);
      setTimeout(() => {
        voice.presence.disconnect();
        voice.cut.disconnect();
        voice.cabin.disconnect();
        voice.whine.disconnect();
        voice.road.gain.disconnect();
        voice.transmission.disconnect();
      }, 240);
      this.onboard = null;
    }

    releaseSlot(slot, now) {
      if (!slot.carId) return;
      slot.chase.loop.stop(now);
      slot.engine.loop.stop(now);
      target(slot.gain.gain, 0, now, 0.035);
      const retiredGain = slot.gain;
      setTimeout(() => retiredGain.disconnect(), 220);
      slot.carId = null;
    }

    releaseAll(now) {
      this.releaseOnboard(now);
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
      chassis.type = "lowshelf";
      chassis.frequency.value = 240;
      chassis.gain.value = 3;
      cabin.type = "lowpass";
      cabin.frequency.value = 2000;
      cabin.Q.value = 0.55;
      presence.gain.value = 0;
      presence.connect(cut).connect(chassis).connect(cabin).connect(this.master);

      const transmission = this.ctx.createOscillator(), whine = this.ctx.createGain();
      transmission.type = "triangle";
      whine.gain.value = 0;
      transmission.connect(whine).connect(cabin);
      transmission.start(now);
      const road = this.channel(cabin, profile(car), "cabin_road", car.id);
      const voice = { id: car.id, presence, cut, cabin, transmission, whine, road, channels: {},
        lastCut: -Infinity, load: null, mixedAt: now };
      this.onboard = voice;
      return voice;
    }

    blendOnboard(car, drive, paused, now) {
      const voice = this.onboardVoice(car, now);
      const limited = car.pit_phase !== "race" && (car.pit_phase !== "entry" || car.v * 3.6 <= 61);
      const state = drive.ev ? "ev_whine" : car.pit_phase === "service" ? "service" : limited ? "pit_limiter" : "drive";
      const load = engineLoad(car);
      const dt = now - voice.mixedAt;
      voice.mixedAt = now;
      voice.load = voice.load === null ? load : voice.load + (load - voice.load) * (1 - Math.exp(-dt / 0.15));
      const demand = voice.load;
      const roadSpeed = clamp(car.v / 85, 0, 1);
      const revWeight = clamp((drive.rpm - 3600) / 2600, 0, 1);
      const recorded = 0.48 * revWeight ** 2 * (3 - 2 * revWeight);
      target(voice.cabin.frequency, 1250 + 1650 * roadSpeed + 650 * demand, now, 0.11);
      target(voice.transmission.frequency, 175 + car.v * (7.5 + 0.38 * drive.gear), now, 0.075);
      target(voice.whine.gain, !paused && state === "drive" ? roadSpeed * (0.009 + 0.009 * demand) : 0, now);
      target(voice.road.gain.gain, paused ? 0 : 0.18 * roadSpeed ** 1.25, now, 0.11);
      voice.road.loop.pitch(0.7 + 0.6 * roadSpeed, now);
      const channels = {
        int_on_throttle: state === "drive" ? 0.60 * demand : 0,
        int_off_throttle: state === "drive" ? 0.85 + 0.12 * demand : state === "pit_limiter" ? 0.35 : 0,
        pit_limiter: state === "pit_limiter" ? (car.v < 0.3 ? 0.26 : 0.72) : 0,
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
        channel.loop.pitch(rate, now, recorded);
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
      const ctx = this.ctx, now = ctx.currentTime;
      const source = ctx.createBufferSource(), gain = ctx.createGain(), stereo = ctx.createStereoPanner();
      source.buffer = this.samples.event(key, state, id);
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
      const chase = this.channel(filter, key, "ext_chase", car.id);
      const engine = this.channel(filter, key, "int_off_throttle", car.id);
      Object.assign(slot, { carId: car.id, filter, stereo, gain, absentSince: null, chase, engine });
      this.samples.request(profile(car), "ext_flyby", car.id);
    }

    spatialize(neighbors, now) {
      const byId = new Map(neighbors.map(item => [item.car.id, item]));
      for (const slot of this.slots) {
        if (!slot.carId) continue;
        if (byId.has(slot.carId)) slot.absentSince = null;
        else {
          slot.absentSince ??= now;
          target(slot.gain.gain, 0, now);
          if (now - slot.absentSince >= 0.32) this.releaseSlot(slot, now);
        }
      }
      for (const item of neighbors) {
        const { car, ds, d, pan, dv } = item;
        let slot = this.slots.find(candidate => candidate.carId === car.id);
        if (!slot) {
          slot = this.slots.find(candidate => !candidate.carId);
          if (slot) this.openSlot(slot, car);
        }
        const doppler = clamp(1 + dv / 343, 0.70, 1.30);
        const drive = this.drives.get(car.id), ice = !drive.ev && car.pit_phase !== "service";
        if (slot) {
          target(slot.gain.gain, attenuation(d), now, 0.08);
          target(slot.stereo.pan, pan, now);
          target(slot.filter.frequency, ds > 0 ? 2200 : 6500, now);
          const demand = engineLoad(car), pitch = drive.rpm / 7100 * doppler;
          target(slot.chase.gain.gain, ice ? 0.25 + 0.40 * demand : 0, now);
          target(slot.engine.gain.gain, ice ? 0.34 + 0.21 * (1 - demand) : 0, now);
          slot.chase.loop.pitch(pitch, now);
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
      return this.slots.filter(slot => byId.has(slot.carId)).length;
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
            this.listener = focus.id;
          }
          this.blendOnboard(focus, drive, paused, now);
          count = this.spatialize(play ? nearbyCars(cars, focus, track.length) : [], now);
        } else this.releaseAll(now);
      }
      const rpm = drive ? Math.round(drive.rpm / 10) * 10 : 0;
      const pitLimited = focus?.pit_phase !== "race" && (focus?.pit_phase !== "entry" || focus.v * 3.6 <= 61);
      const mode = drive?.ev ? "EV" : pitLimited ? "Pit limiter" : `G${(drive?.gear ?? 0) + 1}`;
      const text = drive ? `Onboard #${focus.number} ${make(focus)} · ${mode} @ ${rpm.toLocaleString()} RPM · ${count} nearby within 140 m`
        : "Onboard — · Proximity 0";
      if (this.readout.textContent !== text) this.readout.textContent = text;
    }
  }

  globalThis.WECAudio = { RaceAudio, attenuation, nearbyCars, gearbox, signedDistance };
})();
