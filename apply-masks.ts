import { existsSync, mkdirSync, readdirSync, renameSync, rmSync, statSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { runOrThrow } from "./extract-frames-to-colmap.ts";

type CliOptions =
	| {
		mode: "video";
		maskVideoPath: string;
	}
	| {
		mode: "images";
		imagesDir: string;
	};

type FrameSuffix = ".png" | ".mask.png";

type FrameMap = Map<string, string>;

type SharedFramePlan = {
	sharedCount: number;
	alphaOnly: string[];
	targetOnly: string[];
};

function usage(): never {
	console.error([
		"Usage:",
		"  bun run apply-masks.ts <maskVideoPath>",
		"  bun run apply-masks.ts <imagesDir>",
		"",
		"Input modes:",
		"  <maskVideoPath>  Extract a mask video, then merge it into the sibling images/ and masks/ directories.",
		"  <imagesDir>      Apply frame_*.mask.png as alpha to matching frame_*.png files; depth/normal files are ignored.",
		"",
		"Requirements:",
		"  - ffmpeg in PATH",
	].join("\n"));
	process.exit(1);
}

function parseArgs(argv: string[]): CliOptions {
	if (argv.length !== 3) {
		usage();
	}

	const inputPath = argv[2];
	if (!inputPath) {
		usage();
	}

	const resolvedPath = resolve(inputPath);
	const stats = statSync(resolvedPath, { throwIfNoEntry: false });
	if (stats?.isDirectory()) {
		return {
			mode: "images",
			imagesDir: resolvedPath,
		};
	}

	return {
		mode: "video",
		maskVideoPath: resolvedPath,
	};
}

function ensureFileExists(filePath: string, description = "Input file"): void {
	const stats = statSync(filePath, { throwIfNoEntry: false });
	if (!stats || !stats.isFile()) {
		throw new Error(`${description} does not exist: ${filePath}`);
	}
}

function ensureDirectoryExists(dirPath: string, description: string): void {
	const stats = statSync(dirPath, { throwIfNoEntry: false });
	if (!stats || !stats.isDirectory()) {
		throw new Error(`${description} directory does not exist: ${dirPath}`);
	}
}

function cleanDirectory(dirPath: string): void {
	rmSync(dirPath, { recursive: true, force: true });
	mkdirSync(dirPath, { recursive: true });
}


function extractMaskFrames(maskVideoPath: string, alphaMasksDir: string): void {
	cleanDirectory(alphaMasksDir);
	runOrThrow(
		"ffmpeg",
		[
			"-hide_banner",
			"-loglevel",
			"error",
			"-y",
			"-i",
			maskVideoPath,
			"-vsync",
			"0",
			"-vf",
			"format=gray",
			join(alphaMasksDir, "frame_%06d.png"),
		],
		false
	);
}

function getFrameId(fileName: string, suffix: FrameSuffix): string | null {
	const pattern = suffix === ".png" ? /^frame_(\d{6})\.png$/i : /^frame_(\d{6})\.mask\.png$/i;
	const match = pattern.exec(fileName);
	return match?.[1] ?? null;
}

function listFrameMap(dirPath: string, suffix: FrameSuffix): FrameMap {
	const frames: FrameMap = new Map();

	for (const fileName of readdirSync(dirPath)) {
		const frameId = getFrameId(fileName, suffix);
		if (!frameId) {
			continue;
		}

		frames.set(frameId, join(dirPath, fileName));
	}

	return new Map([...frames.entries()].sort((a, b) => a[0].localeCompare(b[0])));
}

function formatFrameId(frameNumber: number): string {
	return `${frameNumber}`.padStart(6, "0");
}

function buildSharedFramePlan(alphaFrames: FrameMap, targetFrames: FrameMap, label: string): SharedFramePlan {
	if (alphaFrames.size === 0) {
		throw new Error(`No mask frames found for ${label}.`);
	}

	if (targetFrames.size === 0) {
		throw new Error(`No target frames found for ${label}.`);
	}

	let sharedCount = 0;
	const maxCandidateCount = Math.max(alphaFrames.size, targetFrames.size);

	for (let frameNumber = 1; frameNumber <= maxCandidateCount; frameNumber++) {
		const frameId = formatFrameId(frameNumber);
		if (!alphaFrames.has(frameId) || !targetFrames.has(frameId)) {
			break;
		}
		sharedCount++;
	}

	if (sharedCount === 0) {
		throw new Error(`No overlapping frame sequence starting at frame_000001 was found for ${label}.`);
	}

	const alphaOnly = [...alphaFrames.keys()].filter((frameId) => !targetFrames.has(frameId));
	const targetOnly = [...targetFrames.keys()].filter((frameId) => !alphaFrames.has(frameId));

	return {
		sharedCount,
		alphaOnly,
		targetOnly,
	};
}

function logSharedFramePlan(label: string, plan: SharedFramePlan): void {
	if (plan.alphaOnly.length === 0 && plan.targetOnly.length === 0) {
		return;
	}

	const skipped: string[] = [];
	if (plan.alphaOnly.length > 0) {
		skipped.push(`mask-video-only frames: ${plan.alphaOnly.map((frameId) => `frame_${frameId}`).join(", ")}`);
	}
	if (plan.targetOnly.length > 0) {
		skipped.push(`target-only frames: ${plan.targetOnly.map((frameId) => `frame_${frameId}`).join(", ")}`);
	}

	console.warn(`Warning: merging ${plan.sharedCount} shared frames for ${label}; skipping ${skipped.join("; ")}.`);
}

type MergeMode = "gray" | "transparent";

function mergeMaskSequence(
	targetPattern: string,
	alphaPattern: string,
	outputPattern: string,
	frameCount: number,
	mode: MergeMode = "gray"
): void {
	const filter =
		mode === "transparent"
			? "[0:v]format=rgba[base];[1:v]format=gray[alpha];[base][alpha]alphamerge[out]"
			: "[0:v]format=gray[base];[1:v]format=gray[alpha];[base][alpha]blend=all_mode=multiply[out]";
	runOrThrow(
		"ffmpeg",
		[
			"-hide_banner",
			"-loglevel",
			"error",
			"-y",
			"-start_number",
			"1",
			"-i",
			targetPattern,
			"-start_number",
			"1",
			"-i",
			alphaPattern,
			"-frames:v",
			String(frameCount),
			"-vsync",
			"0",
			"-filter_complex",
			filter,
			"-map",
			"[out]",
			outputPattern,
		],
		false
	);
}

function replaceFiles(sourceDir: string, targetDir: string): void {
	for (const fileName of readdirSync(sourceDir)) {
		const sourcePath = join(sourceDir, fileName);
		const targetPath = join(targetDir, fileName);

		if (existsSync(targetPath)) {
			rmSync(targetPath);
		}

		renameSync(sourcePath, targetPath);
	}
}

function applyMasksToImagesFolder(imagesDir: string): void {
	ensureDirectoryExists(imagesDir, "Images");

	const alphaFrames = listFrameMap(imagesDir, ".mask.png");
	const targetFrames = listFrameMap(imagesDir, ".png");
	const imagePlan = buildSharedFramePlan(alphaFrames, targetFrames, imagesDir);
	const sharedFrameCount = imagePlan.sharedCount;

	logSharedFramePlan(imagesDir, imagePlan);

	const tempDir = join(imagesDir, ".apply-masks");
	cleanDirectory(tempDir);
	try {
		mergeMaskSequence(
			join(imagesDir, "frame_%06d.png"),
			join(imagesDir, "frame_%06d.mask.png"),
			join(tempDir, "frame_%06d.png"),
			sharedFrameCount,
			"transparent"
		);
		replaceFiles(tempDir, imagesDir);
	} finally {
		rmSync(tempDir, { recursive: true, force: true });
	}

	console.log(`Merged mask frames into ${imagesDir}.`);
}

function applyMasksFromVideo(maskVideoPath: string): void {
	ensureFileExists(maskVideoPath, "Mask video");

	const videoDir = dirname(maskVideoPath);
	const imagesDir = join(videoDir, "images");
	const masksDir = join(videoDir, "masks");
	const alphaMasksDir = join(videoDir, "alpha_masks");
	const tempImagesDir = join(videoDir, ".apply-masks-images");
	const tempMasksDir = join(videoDir, ".apply-masks-masks");

	ensureDirectoryExists(imagesDir, "Images");
	ensureDirectoryExists(masksDir, "Masks");

	console.log(`Mask video: ${maskVideoPath}`);
	console.log(`Images dir: ${imagesDir}`);
	console.log(`Masks dir: ${masksDir}`);
	console.log(`Temp mask dir: ${alphaMasksDir}`);

	try {
		extractMaskFrames(maskVideoPath, alphaMasksDir);

		const alphaFrames = listFrameMap(alphaMasksDir, ".png");
		const imageMaskFrames = listFrameMap(imagesDir, ".mask.png");
		const maskFrames = listFrameMap(masksDir, ".png");
		const imagePlan = buildSharedFramePlan(alphaFrames, imageMaskFrames, imagesDir);
		const maskPlan = buildSharedFramePlan(alphaFrames, maskFrames, masksDir);
		const sharedFrameCount = Math.min(imagePlan.sharedCount, maskPlan.sharedCount);

		if (sharedFrameCount <= 0) {
			throw new Error("No shared frames are available to merge.");
		}

		logSharedFramePlan(imagesDir, imagePlan);
		logSharedFramePlan(masksDir, maskPlan);
		if (imagePlan.sharedCount !== maskPlan.sharedCount) {
			console.warn(
				`Warning: images and masks have different shared counts (${imagePlan.sharedCount} vs ${maskPlan.sharedCount}); merging the first ${sharedFrameCount} frames only.`
			);
		}

		cleanDirectory(tempImagesDir);
		cleanDirectory(tempMasksDir);

		mergeMaskSequence(
			join(imagesDir, "frame_%06d.mask.png"),
			join(alphaMasksDir, "frame_%06d.png"),
			join(tempImagesDir, "frame_%06d.mask.png"),
			sharedFrameCount
		);
		mergeMaskSequence(
			join(masksDir, "frame_%06d.png"),
			join(alphaMasksDir, "frame_%06d.png"),
			join(tempMasksDir, "frame_%06d.png"),
			sharedFrameCount
		);

		replaceFiles(tempImagesDir, imagesDir);
		replaceFiles(tempMasksDir, masksDir);
	} finally {
		rmSync(tempImagesDir, { recursive: true, force: true });
		rmSync(tempMasksDir, { recursive: true, force: true });
		rmSync(alphaMasksDir, { recursive: true, force: true });
	}

	console.log(`Merged mask video frames into ${imagesDir} and ${masksDir}.`);
}

function main(): void {
	const argv = typeof Bun !== "undefined" ? Bun.argv : process.argv;
	const opts = parseArgs(argv);

	if (opts.mode === "images") {
		applyMasksToImagesFolder(opts.imagesDir);
		return;
	}

	applyMasksFromVideo(opts.maskVideoPath);
}

if (import.meta.main) {
	main();
}
