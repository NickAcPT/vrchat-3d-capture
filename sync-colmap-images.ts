import { existsSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { basename, isAbsolute, join, normalize, resolve } from "node:path";

type CliOptions = {
  targetPath: string;
};

type ImageEntry = {
  headerLine: string;
  pointsLine: string;
  imageName: string;
};

function usage(): never {
  console.error("Usage: bun run sync-colmap-images.ts <colmapDirOrImagesTxtPath>");
  process.exit(1);
}

function parseArgs(argv: string[]): CliOptions {
  const targetPath = argv[2];
  if (!targetPath) {
    usage();
  }

  return { targetPath: resolve(targetPath) };
}

function resolvePaths(targetPath: string): { imagesTxtPath: string; imagesDir: string } {
  const isImagesTxt = targetPath.toLowerCase().endsWith("images.txt");
  const baseDir = isImagesTxt ? resolve(targetPath, "..") : targetPath;
  const imagesTxtPath = isImagesTxt ? targetPath : join(baseDir, "images.txt");
  const imagesDir = join(baseDir, "images");

  if (!existsSync(imagesTxtPath)) {
    throw new Error(`images.txt not found: ${imagesTxtPath}`);
  }

  if (!existsSync(imagesDir)) {
    throw new Error(`images directory not found: ${imagesDir}`);
  }

  return { imagesTxtPath, imagesDir };
}

function listImageFiles(imagesDir: string): Set<string> {
  const imageNames = readdirSync(imagesDir)
    .filter((name) => name.toLowerCase().endsWith(".png"))
    .map((name) => name.toLowerCase());
  return new Set(imageNames);
}

function extractImageName(headerLine: string): string {
  const trimmed = headerLine.trim();
  if (trimmed.length === 0 || trimmed.startsWith("#")) {
    throw new Error(`Invalid image entry header line: ${headerLine}`);
  }

  const parts = trimmed.split(/\s+/);
  if (parts.length < 10) {
    throw new Error(`Malformed image entry header line: ${headerLine}`);
  }

  return parts.slice(9).join(" ");
}

function normalizeImageName(imageName: string): string {
  return basename(normalize(imageName)).toLowerCase();
}

function parseImagesTxt(contents: string): { headerLines: string[]; entries: ImageEntry[] } {
  const lines = contents.split(/\r?\n/);
  const headerLines: string[] = [];
  const entries: ImageEntry[] = [];

  let index = 0;
  while (index < lines.length) {
    const line = lines[index] ?? "";
    if (line.startsWith("#") || line.trim().length === 0) {
      headerLines.push(line);
      index++;
      continue;
    }

    const headerLine = line;
    const pointsLine = lines[index + 1] ?? "";
    entries.push({
      headerLine,
      pointsLine,
      imageName: extractImageName(headerLine),
    });
    index += 2;
  }

  return { headerLines, entries };
}

function rewriteImageCountHeader(headerLines: string[], imageCount: number): string[] {
  return headerLines.map((line) => {
    if (line.startsWith("# Number of images:")) {
      return `# Number of images: ${imageCount}`;
    }
    return line;
  });
}

function buildOutput(headerLines: string[], entries: ImageEntry[]): string {
  const outputLines = [...rewriteImageCountHeader(headerLines, entries.length)];

  for (const entry of entries) {
    outputLines.push(entry.headerLine);
    outputLines.push(entry.pointsLine);
  }

  return `${outputLines.join("\n")}\n`;
}

function main(): void {
  const argv = typeof Bun !== "undefined" ? Bun.argv : process.argv;
  const opts = parseArgs(argv);
  const { imagesTxtPath, imagesDir } = resolvePaths(opts.targetPath);
  const imagesTxt = readFileSync(imagesTxtPath, "utf8");
  const { headerLines, entries } = parseImagesTxt(imagesTxt);
  const existingImages = listImageFiles(imagesDir);

  const keptEntries: ImageEntry[] = [];
  const removedEntries: ImageEntry[] = [];
  const referencedImages = new Set<string>();

  for (const entry of entries) {
    const normalizedName = normalizeImageName(entry.imageName);
    referencedImages.add(normalizedName);

    if (existingImages.has(normalizedName)) {
      keptEntries.push(entry);
    } else {
      removedEntries.push(entry);
    }
  }

  const extraImages = [...existingImages].filter((imageName) => !referencedImages.has(imageName)).sort();

  writeFileSync(imagesTxtPath, buildOutput(headerLines, keptEntries), "utf8");

  console.log(`images.txt: ${imagesTxtPath}`);
  console.log(`images dir: ${imagesDir}`);
  console.log(`Kept ${keptEntries.length} image entries.`);
  console.log(`Removed ${removedEntries.length} image entries that no longer exist on disk.`);

  if (removedEntries.length > 0) {
    console.log("Removed entries:");
    for (const entry of removedEntries) {
      console.log(`  - ${entry.imageName}`);
    }
  }

  if (extraImages.length > 0) {
    console.log(`Found ${extraImages.length} image files with no images.txt entry:`);
    for (const imageName of extraImages) {
      console.log(`  - images/${imageName}`);
    }
  }
}

main();