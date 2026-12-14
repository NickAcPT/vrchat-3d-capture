import type { DecodeRequest, DecodeResult } from "./decode-worker.ts";

type Pending = { resolve: (r: DecodeResult) => void; reject: (e: Error) => void };

/** A small pool of decode workers; requests queue when all are busy. */
export class DecodePool {
  private workers: Worker[] = [];
  private idle: Worker[] = [];
  private queue: Array<{ request: DecodeRequest; transfer: Transferable[]; pending: Pending }> = [];
  private busy = new Map<Worker, Pending>();
  private nextJob = 1;

  constructor(readonly size = Math.max(2, Math.min(4, navigator.hardwareConcurrency - 1))) {}

  private spawn(): Worker {
    const worker = new Worker(new URL("./decode-worker.ts", import.meta.url).href);
    worker.onmessage = (event: MessageEvent<DecodeResult>) => {
      const pending = this.busy.get(worker);
      this.busy.delete(worker);
      pending?.resolve(event.data);
      this.release(worker);
    };
    worker.onerror = (event) => {
      const pending = this.busy.get(worker);
      this.busy.delete(worker);
      pending?.reject(new Error(`Decode worker failed: ${event.message}`));
      this.workers = this.workers.filter((w) => w !== worker);
      worker.terminate();
      this.drain();
    };
    this.workers.push(worker);
    return worker;
  }

  private release(worker: Worker): void {
    const next = this.queue.shift();
    if (next) {
      this.busy.set(worker, next.pending);
      worker.postMessage(next.request, next.transfer);
    } else {
      this.idle.push(worker);
    }
  }

  private drain(): void {
    while (this.queue.length && (this.idle.length || this.workers.length < this.size)) {
      this.release(this.idle.pop() ?? this.spawn());
    }
  }

  /** `transfer`: buffers handed to the worker instead of copied (unusable here afterwards). */
  decode(request: Omit<DecodeRequest, "job">, transfer: Transferable[] = []): Promise<DecodeResult> {
    return new Promise((resolve, reject) => {
      this.queue.push({ request: { ...request, job: this.nextJob++ }, transfer, pending: { resolve, reject } });
      this.drain();
    });
  }
}

export const decodePool = new DecodePool();
