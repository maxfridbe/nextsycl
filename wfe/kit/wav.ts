/** A recording as a 16-bit mono WAV (the server decodes WAV, MP3, FLAC, Ogg and M4A, not the browser recorder's webm). */

export function encodeWav(pieces: Float32Array[], rate: number): ArrayBuffer {
  const n = pieces.reduce((a, p) => a + p.length, 0);
  const buf = new ArrayBuffer(44 + n * 2);
  const v = new DataView(buf);
  const str = (o: number, s: string) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)); };
  str(0, "RIFF");
  v.setUint32(4, 36 + n * 2, true);
  str(8, "WAVE");
  str(12, "fmt ");
  v.setUint32(16, 16, true);
  v.setUint16(20, 1, true);
  v.setUint16(22, 1, true);
  v.setUint32(24, rate, true);
  v.setUint32(28, rate * 2, true);
  v.setUint16(32, 2, true);
  v.setUint16(34, 16, true);
  str(36, "data");
  v.setUint32(40, n * 2, true);
  let o = 44;
  for (const p of pieces) {
    for (let i = 0; i < p.length; i++) {
      const s = Math.max(-1, Math.min(1, p[i] ?? 0));
      v.setInt16(o, s < 0 ? s * 0x8000 : s * 0x7fff, true);
      o += 2;
    }
  }
  return buf;
}

export function toDataUrl(buf: ArrayBuffer, type: string): string {
  const bytes = new Uint8Array(buf);
  let s = "";
  for (let i = 0; i < bytes.length; i += 0x8000) s += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  return `data:${type};base64,${btoa(s)}`;
}

/** Records the microphone until stop(): its data: URL (WAV) and length. One at a time. */
export class MicRecorder {
  private ctx: AudioContext | null = null;
  private stream: MediaStream | null = null;
  private node: ScriptProcessorNode | null = null;
  private pieces: Float32Array[] = [];
  private rate = 44100;
  recording = false;
  /** seconds so far (for a clock) */
  seconds(): number {
    return this.pieces.reduce((a, p) => a + p.length, 0) / this.rate;
  }
  async start(): Promise<void> {
    this.stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false } });
    this.ctx = new AudioContext();
    this.rate = this.ctx.sampleRate;
    this.pieces = [];
    const src = this.ctx.createMediaStreamSource(this.stream);
    this.node = this.ctx.createScriptProcessor(4096, 1, 1);
    this.node.onaudioprocess = (e) => { this.pieces.push(new Float32Array(e.inputBuffer.getChannelData(0))); };
    src.connect(this.node);
    this.node.connect(this.ctx.destination);
    this.recording = true;
  }
  async stop(): Promise<{ url: string; seconds: number }> {
    const seconds = this.seconds();
    this.node?.disconnect();
    this.stream?.getTracks().forEach((t) => t.stop());
    await this.ctx?.close();
    this.recording = false;
    const url = toDataUrl(encodeWav(this.pieces, this.rate), "audio/wav");
    this.pieces = [];
    return { url, seconds };
  }
}
