// Command-line flags shared by the server and CLI: --root <dir>, --port <n>.
function flag(name: string): string | undefined {
  const i = Bun.argv.indexOf(`--${name}`);
  return i >= 0 ? Bun.argv[i + 1] : undefined;
}

export const ROOT_FLAG = flag("root");
export const PORT_FLAG = flag("port");
