import { dlopen } from "bun:ffi";

const SYNCHRONIZE = 0x00100000;
const WAIT_TIMEOUT = 0x102;
const POLL_MILLISECONDS = 500;

/** Calls `onExit` once the process that started this one has exited. Windows only. */
export function onParentExit(onExit: () => void): void {
  const { symbols: kernel32 } = dlopen("kernel32.dll", {
    OpenProcess: { args: ["u32", "bool", "u32"], returns: "u64" },
    WaitForSingleObject: { args: ["u64", "u32"], returns: "u32" },
  });
  // Holding a handle keeps the process ID from being reused. None = it has already exited.
  const parent = kernel32.OpenProcess(SYNCHRONIZE, false, process.ppid);
  const timer = setInterval(() => {
    if (parent && kernel32.WaitForSingleObject(parent, 0) === WAIT_TIMEOUT) return;
    clearInterval(timer);
    onExit();
  }, POLL_MILLISECONDS);
}
