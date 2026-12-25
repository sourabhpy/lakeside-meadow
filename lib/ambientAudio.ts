"use client";

export type WeatherMode = "clear" | "wind" | "rain";

type TrackKey = "birds" | "crickets" | "wind" | "rain" | "calmStorm";

const TRACK_URLS: Record<TrackKey, string> = {
  birds: "/audio/birds-singing.wav",
  crickets: "/audio/night-crickets.wav",
  wind: "/audio/wind-ambience.wav",
  rain: "/audio/rain-thunderstorm.wav",
  calmStorm: "/audio/calm-thunderstorm.wav",
};

class AmbientAudioEngine {
  private ctx: AudioContext | null = null;
  private masterGain: GainNode | null = null;
  private trackGains: Partial<Record<TrackKey, GainNode>> = {};
  private cachedBuffers: Partial<Record<TrackKey, AudioBuffer>> = {};
  private loadedTracks = new Set<TrackKey>();
  private loadingTracks = new Set<TrackKey>();
  private thunderNoiseBuffer: AudioBuffer | null = null;
  private ropeStretchBuffer: AudioBuffer | null = null;
  private ropeStretchLoading = false;
  private treeStretchNodes: {
    src: AudioBufferSourceNode;
    gain: GainNode;
    lastRatio: number;
  } | null = null;
  private isPlaying = true;
  private isDark = true;
  private frozen = false;
  private weather: WeatherMode = "clear";
  private weatherListeners = new Set<() => void>();

  private ensureContext() {
    if (this.ctx) return;
    const AudioCtx =
      window.AudioContext ||
      (window as unknown as { webkitAudioContext: typeof AudioContext })
        .webkitAudioContext;
    if (!AudioCtx) return;

    const ctx = new AudioCtx();
    this.ctx = ctx;

    const master = ctx.createGain();
    master.gain.value = 0;
    master.connect(ctx.destination);
    this.masterGain = master;

    ctx.onstatechange = () => {
      if (ctx.state === "running" && this.isPlaying && !this.frozen && this.masterGain) {
        this.updateMix();
        this.masterGain.gain.setTargetAtTime(0.26, ctx.currentTime, 0.25);
      }
    };

    // Noise buffer kept solely for occasional lightning thunderclaps
    const bufferSize = ctx.sampleRate * 4;
    const noiseBuffer = ctx.createBuffer(1, bufferSize, ctx.sampleRate);
    this.thunderNoiseBuffer = noiseBuffer;
    const data = noiseBuffer.getChannelData(0);
    let b0 = 0, b1 = 0, b2 = 0, b3 = 0, b4 = 0, b5 = 0, b6 = 0;
    for (let i = 0; i < bufferSize; i++) {
      const white = Math.random() * 2 - 1;
      b0 = 0.99886 * b0 + white * 0.0555179;
      b1 = 0.99332 * b1 + white * 0.0750759;
      b2 = 0.96900 * b2 + white * 0.1538520;
      b3 = 0.86650 * b3 + white * 0.3104856;
      b4 = 0.55000 * b4 + white * 0.5329522;
      b5 = -0.7616 * b5 - white * 0.0168980;
      data[i] = (b0 + b1 + b2 + b3 + b4 + b5 + b6 + white * 0.5362) * 0.08;
      b6 = white * 0.115926;
    }

    // Create GainNodes for each real audio track
    (Object.keys(TRACK_URLS) as TrackKey[]).forEach((key) => {
      const gain = ctx.createGain();
      gain.gain.value = 0;
      gain.connect(master);
      this.trackGains[key] = gain;
    });
  }

  private async ensureTrackLoaded(key: TrackKey) {
    if (!this.ctx || !this.trackGains[key]) return;
    if (this.loadedTracks.has(key) || this.loadingTracks.has(key)) return;
    this.loadingTracks.add(key);

    try {
      let audioBuf = this.cachedBuffers[key];
      if (!audioBuf) {
        const res = await fetch(TRACK_URLS[key]);
        if (!res.ok) return;
        const arr = await res.arrayBuffer();
        if (!this.ctx) return;
        audioBuf = await this.ctx.decodeAudioData(arr);
        this.cachedBuffers[key] = audioBuf;
      }
      if (!this.ctx || !this.trackGains[key]) return;

      const src = this.ctx.createBufferSource();
      src.buffer = audioBuf;
      src.loop = true;
      src.connect(this.trackGains[key]!);
      src.start();
      this.loadedTracks.add(key);
    } catch {
      // Ignore fetch/decode errors
    } finally {
      this.loadingTracks.delete(key);
    }
  }

  private updateMix() {
    if (!this.ctx) return;
    const now = this.ctx.currentTime;

    const targets: Record<TrackKey, number> = {
      birds: this.weather === "clear" && !this.isDark ? 0.38 : 0,
      crickets: this.weather === "clear" && this.isDark ? 0.38 : 0,
      wind: this.weather === "wind" ? 0.42 : 0,
      rain: this.weather === "rain" && !this.isDark ? 0.44 : this.weather === "rain" ? 0.20 : 0,
      calmStorm: this.weather === "rain" && this.isDark ? 0.44 : this.weather === "rain" ? 0.16 : 0,
    };

    (Object.keys(targets) as TrackKey[]).forEach((key) => {
      const gain = this.trackGains[key];
      if (!gain) return;
      if (targets[key] > 0 && this.isPlaying) {
        void this.ensureTrackLoaded(key);
      }
      gain.gain.setTargetAtTime(targets[key], now, 0.45);
    });
  }

  public setFrozen(frozen: boolean) {
    if (this.frozen === frozen) return;
    this.frozen = frozen;
    if (!this.ctx || !this.masterGain) return;
    if (frozen) {
      this.masterGain.gain.setTargetAtTime(0, this.ctx.currentTime, 0.08);
    } else if (this.isPlaying && this.ctx.state === "running") {
      this.updateMix();
      this.masterGain.gain.setTargetAtTime(0.26, this.ctx.currentTime, 0.25);
    }
  }

  public setDark(dark: boolean) {
    if (this.isDark === dark) return;
    this.isDark = dark;
    if (this.ctx && this.isPlaying) {
      this.updateMix();
    }
  }

  public setWeather(mode: WeatherMode) {
    if (this.weather !== mode) {
      this.weather = mode;
      this.weatherListeners.forEach((fn) => fn());
    }
    if (this.ctx && this.isPlaying) {
      this.updateMix();
    }
  }

  public getWeather = (): WeatherMode => {
    return this.weather;
  };

  public subscribeWeather = (listener: () => void): (() => void) => {
    this.weatherListeners.add(listener);
    return () => {
      this.weatherListeners.delete(listener);
    };
  };

  public async preloadAll(onProgress?: (loaded: number, total: number) => void): Promise<void> {
    this.ensureContext();
    const keys = Object.keys(TRACK_URLS) as TrackKey[];
    const total = keys.length;
    if (!this.ctx) {
      onProgress?.(total, total);
      return;
    }
    const primary: TrackKey =
      this.weather === "rain"
        ? this.isDark
          ? "calmStorm"
          : "rain"
        : this.weather === "wind"
          ? "wind"
          : this.isDark
            ? "crickets"
            : "birds";
    let loaded = 0;
    const step = async (key: TrackKey) => {
      await this.ensureTrackLoaded(key);
      loaded += 1;
      onProgress?.(loaded, total);
    };
    // Load the currently active track first so playback starts immediately, then preload the rest in parallel
    await step(primary);
    await Promise.all([
      ...keys.filter((k) => k !== primary).map((key) => step(key)),
      this.ensureRopeStretchLoaded(),
    ]);
  }

  private async ensureRopeStretchLoaded(): Promise<void> {
    if (!this.ctx || this.ropeStretchBuffer || this.ropeStretchLoading) return;
    this.ropeStretchLoading = true;
    try {
      const res = await fetch("/audio/rope-stretch.mp3");
      if (!res.ok) return;
      const arr = await res.arrayBuffer();
      if (!this.ctx) return;
      this.ropeStretchBuffer = await this.ctx.decodeAudioData(arr);
    } catch {
      // Ignore fetch/decode errors
    } finally {
      this.ropeStretchLoading = false;
    }
  }

  public triggerThunder(intensity = 1) {
    if (this.frozen || !this.isPlaying || !this.ctx || !this.thunderNoiseBuffer) return;

    const ctx = this.ctx;
    const now = ctx.currentTime;
    const src = ctx.createBufferSource();
    src.buffer = this.thunderNoiseBuffer;
    src.loop = true;
    src.playbackRate.value = 0.78 + Math.random() * 0.44;

    // 3 distinct thunder characters: 0 = sharp close crack, 1 = rolling multi-echo, 2 = distant deep rumble
    const variant = Math.floor(Math.random() * 3);
    const duration = variant === 0 ? 8.2 + Math.random() * 1.8 : variant === 1 ? 9.2 + Math.random() * 2.0 : 8.8 + Math.random() * 2.2;

    const filter = ctx.createBiquadFilter();
    filter.type = "lowpass";
    const startFreq =
      variant === 0 ? 1400 + Math.random() * 700 : variant === 1 ? 700 + Math.random() * 320 : 340 + Math.random() * 160;
    const endFreq = 58 + Math.random() * 30;
    filter.frequency.setValueAtTime(startFreq, now);
    filter.frequency.exponentialRampToValueAtTime(endFreq, now + duration * 0.78);
    filter.Q.value = variant === 0 ? 1.15 : 0.7 + Math.random() * 0.35;

    const gain = ctx.createGain();
    const peak = Math.min(0.95, Math.max(0.28, intensity * (0.50 + Math.random() * 0.16)));
    gain.gain.setValueAtTime(0.001, now);

    if (variant === 0) {
      // Sharp close crack + heavy aftershock & lingering growl
      gain.gain.linearRampToValueAtTime(peak, now + 0.025);
      gain.gain.exponentialRampToValueAtTime(peak * 0.32, now + 0.35);
      gain.gain.linearRampToValueAtTime(peak * 0.68, now + 0.62);
      gain.gain.exponentialRampToValueAtTime(peak * 0.24, now + 2.8);
      gain.gain.exponentialRampToValueAtTime(peak * 0.10, now + 4.8);
      gain.gain.exponentialRampToValueAtTime(0.001, now + duration);
    } else if (variant === 1) {
      // Rolling staggered echoes across the sky
      gain.gain.linearRampToValueAtTime(peak * 0.85, now + 0.07);
      gain.gain.exponentialRampToValueAtTime(peak * 0.38, now + 0.45);
      gain.gain.linearRampToValueAtTime(peak * 0.72, now + 0.95);
      gain.gain.exponentialRampToValueAtTime(peak * 0.32, now + 1.9);
      gain.gain.linearRampToValueAtTime(peak * 0.48, now + 2.7);
      gain.gain.exponentialRampToValueAtTime(peak * 0.16, now + 5.0);
      gain.gain.exponentialRampToValueAtTime(0.001, now + duration);
    } else {
      // Distant deep sub-bass rumble
      gain.gain.linearRampToValueAtTime(peak * 0.75, now + 0.22);
      gain.gain.exponentialRampToValueAtTime(peak * 0.55, now + 1.6);
      gain.gain.linearRampToValueAtTime(peak * 0.64, now + 2.6);
      gain.gain.exponentialRampToValueAtTime(peak * 0.22, now + 5.2);
      gain.gain.exponentialRampToValueAtTime(0.001, now + duration);
    }

    src.connect(filter);
    filter.connect(gain);
    if (typeof ctx.createStereoPanner === "function") {
      const panner = ctx.createStereoPanner();
      panner.pan.value = (Math.random() - 0.5) * 1.3;
      gain.connect(panner);
      panner.connect(ctx.destination);
    } else {
      gain.connect(ctx.destination);
    }

    const offset = Math.random() * 2.5;
    src.start(now, offset);
    src.stop(now + duration + 0.15);
  }

  public triggerGrassRustle(_intensity: number) {
    // Artificial grass rustle removed per user request
    void _intensity;
  }

  public triggerGrassPluck(strandCount = 3, pullSpeed = 250) {
    if (this.frozen || !this.isPlaying) return;
    this.ensureContext();
    if (!this.ctx) return;
    const ctx = this.ctx;
    if (ctx.state === "suspended") {
      void ctx.resume().catch(() => { });
    }

    const now = ctx.currentTime;
    const countFactor = Math.max(0.4, Math.min(1.35, strandCount / 6));
    const speedFactor = Math.max(0.75, Math.min(1.25, pullSpeed / 320));
    const panVal = (Math.random() - 0.5) * 0.85;

    // Helper for a short organic fibrous noise buffer
    const createNoiseSrc = (durSec: number) => {
      const len = Math.max(1, Math.floor(ctx.sampleRate * durSec));
      const buf = ctx.createBuffer(1, len, ctx.sampleRate);
      const ch = buf.getChannelData(0);
      let prev = 0;
      for (let i = 0; i < len; i++) {
        const w = Math.random() * 2 - 1;
        prev = prev * 0.35 + w * 0.65;
        ch[i] = prev;
      }
      const src = ctx.createBufferSource();
      src.buffer = buf;
      return src;
    };

    const routeOut = (node: AudioNode) => {
      if (typeof ctx.createStereoPanner === "function") {
        const panner = ctx.createStereoPanner();
        panner.pan.value = panVal;
        node.connect(panner);
        panner.connect(ctx.destination);
      } else {
        node.connect(ctx.destination);
      }
    };

    // 1. Staggered fibrous stem snaps (1 snap for single blade, 2-4 micro-snaps for larger bunches)
    const snapCount = strandCount <= 2 ? 1 : Math.min(4, 1 + Math.floor(strandCount / 3));
    for (let s = 0; s < snapCount; s++) {
      const t0 = now + s * (0.012 + Math.random() * 0.022);
      const snapDur = 0.032 + Math.random() * 0.028;
      const noise = createNoiseSrc(snapDur);

      const bp = ctx.createBiquadFilter();
      bp.type = "bandpass";
      const baseFreq = (1400 + Math.random() * 1400) * speedFactor * (1.12 - s * 0.08);
      bp.frequency.setValueAtTime(baseFreq, t0);
      bp.frequency.exponentialRampToValueAtTime(Math.max(480, baseFreq * 0.48), t0 + snapDur);
      bp.Q.value = 1.6 + Math.random() * 1.4;

      const g = ctx.createGain();
      const peak = (0.11 + Math.random() * 0.06) * Math.min(1.15, countFactor) * (s === 0 ? 1 : 0.65);
      g.gain.setValueAtTime(0.001, t0);
      g.gain.linearRampToValueAtTime(peak, t0 + 0.004);
      g.gain.exponentialRampToValueAtTime(0.001, t0 + snapDur);

      noise.connect(bp);
      bp.connect(g);
      routeOut(g);
      noise.start(t0);
      noise.stop(t0 + snapDur + 0.01);
    }

    // 2. Soft crisp leaf tear / swish tail
    const swishDur = (0.065 + Math.random() * 0.05) * (0.85 + countFactor * 0.25);
    const swishNoise = createNoiseSrc(swishDur);
    const hp = ctx.createBiquadFilter();
    hp.type = "bandpass";
    const startF = 2400 + Math.random() * 1600;
    hp.frequency.setValueAtTime(startF, now);
    hp.frequency.exponentialRampToValueAtTime(startF * (0.55 + Math.random() * 0.35), now + swishDur);
    hp.Q.value = 0.9 + Math.random() * 0.6;

    const swishGain = ctx.createGain();
    swishGain.gain.setValueAtTime(0.001, now);
    swishGain.gain.linearRampToValueAtTime(0.065 * countFactor, now + 0.012);
    swishGain.gain.exponentialRampToValueAtTime(0.001, now + swishDur);

    swishNoise.connect(hp);
    hp.connect(swishGain);
    routeOut(swishGain);
    swishNoise.start(now);
    swishNoise.stop(now + swishDur + 0.01);
  }

  public async startIfEnabled(): Promise<boolean> {
    if (!this.isPlaying) return true;
    this.ensureContext();
    if (!this.ctx || !this.masterGain) return false;
    if (this.ctx.state === "suspended") {
      try {
        await this.ctx.resume();
      } catch {
        return false;
      }
    }
    if ((this.ctx.state as string) !== "running") return false;
    this.updateMix();
    this.masterGain.gain.setTargetAtTime(0.26, this.ctx.currentTime, 0.25);
    return true;
  }

  public async toggle(): Promise<boolean> {
    this.ensureContext();
    if (!this.ctx || !this.masterGain) return false;

    const wasSuspended = this.ctx.state === "suspended";
    if (wasSuspended) {
      await this.ctx.resume();
    }

    // If audio was enabled by default but still suspended, first click unlocks playback instead of muting
    if (wasSuspended && this.isPlaying) {
      this.updateMix();
      this.masterGain.gain.setTargetAtTime(0.26, this.ctx.currentTime, 0.25);
      return true;
    }

    this.isPlaying = !this.isPlaying;
    const now = this.ctx.currentTime;
    if (this.isPlaying) {
      this.updateMix();
      this.masterGain.gain.setTargetAtTime(0.26, now, 0.25);
    } else {
      this.masterGain.gain.setTargetAtTime(0, now, 0.2);
    }
    return this.isPlaying;
  }

  public updateTreeStretch(stretchRatio: number, stretchSpeed: number) {
    if (this.frozen || !this.isPlaying) {
      this.stopTreeStretch(0);
      return;
    }
    this.ensureContext();
    if (!this.ctx) return;
    if (this.ctx.state === "suspended") {
      void this.ctx.resume();
    }
    if (!this.ropeStretchBuffer) {
      void this.ensureRopeStretchLoaded();
      return;
    }

    const ctx = this.ctx;
    const now = ctx.currentTime;
    const clampedRatio = Math.max(0, Math.min(1, stretchRatio));

    if (!this.treeStretchNodes) {
      const src = ctx.createBufferSource();
      src.buffer = this.ropeStretchBuffer;
      src.loop = true;

      const gain = ctx.createGain();
      gain.gain.setValueAtTime(0.0001, now);

      src.connect(gain);
      if (typeof ctx.createStereoPanner === "function") {
        const panner = ctx.createStereoPanner();
        panner.pan.value = 0.25;
        gain.connect(panner);
        panner.connect(ctx.destination);
      } else {
        gain.connect(ctx.destination);
      }

      src.start(now);

      this.treeStretchNodes = {
        src,
        gain,
        lastRatio: clampedRatio,
      };
    }

    const nodes = this.treeStretchNodes;
    nodes.lastRatio = clampedRatio;

    const rate = 0.90 + clampedRatio * 0.30 + Math.min(0.18, stretchSpeed * 0.02);
    nodes.src.playbackRate.setTargetAtTime(rate, now, 0.05);

    const speedFactor = Math.min(1, stretchSpeed / 3.5);
    const targetGain =
      clampedRatio > 0.015 && stretchSpeed > 0.06
        ? 0.28 * (0.35 + 0.65 * clampedRatio) * speedFactor
        : 0.0001;
    nodes.gain.gain.setTargetAtTime(targetGain, now, 0.045);
  }

  public stopTreeStretch(releaseSpeed = 0) {
    void releaseSpeed;
    const nodes = this.treeStretchNodes;
    if (!nodes) return;
    this.treeStretchNodes = null;

    if (!this.ctx) return;
    const now = this.ctx.currentTime;
    nodes.gain.gain.cancelScheduledValues(now);
    nodes.gain.gain.setTargetAtTime(0.0001, now, 0.035);
    try {
      nodes.src.stop(now + 0.16);
    } catch {
      // Ignore already stopped
    }
  }

  public stop() {
    if (!this.ctx || !this.masterGain) return;
    this.isPlaying = false;
    this.masterGain.gain.setTargetAtTime(0, this.ctx.currentTime, 0.15);
  }

  public dispose() {
    this.stopTreeStretch(0);
    this.ropeStretchBuffer = null;
    this.loadedTracks.clear();
    this.loadingTracks.clear();
    this.trackGains = {};
    this.masterGain = null;
    this.thunderNoiseBuffer = null;
    if (this.ctx) {
      this.ctx.close().catch(() => { });
      this.ctx = null;
    }
  }
}

export const ambientAudio = new AmbientAudioEngine();
