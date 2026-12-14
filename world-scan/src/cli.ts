// bun src/cli.ts rebuild <slug>   Rebuild the point cloud + COLMAP files from saved captures.
// bun src/cli.ts rewrite-depths <slug>   Rewrite depths/ (and masks/) from depth_m/ with the project's output settings.
// bun src/cli.ts compress-depths <slug>  Compress an older project's depth_m/*.npy to .npy.zst (lossless, ~40x smaller).
// bun src/cli.ts list             List projects.
import { listProjects, Project } from "./project.ts";

const [command, slug] = Bun.argv.slice(2).filter((a, i, all) => !a.startsWith("--") && !all[i - 1]?.startsWith("--"));

if (command === "list") {
  for (const p of listProjects()) console.log(`${p.slug}\t${p.stations} stations\t${p.captures} photos\t${p.name}`);
} else if (command === "rebuild" && slug) {
  const project = Project.open(slug);
  await project.rebuild((done, total) => process.stdout.write(`\rRebuilding ${done}/${total}`));
  console.log();
  const { images, points, voxelSize, fullPoints, origin } = await project.writeColmap();
  console.log(`Wrote ${images} images and ${points.toLocaleString()} points (of ${fullPoints.toLocaleString()}, ${(voxelSize * 100).toFixed(1)} cm spacing) to ${project.root}; ${origin}`);
} else if (command === "rewrite-depths" && slug) {
  const project = Project.open(slug);
  await project.rewriteDepths((done, total) => process.stdout.write(`\rRewriting ${done}/${total}`));
  const { depthFormat, skyMask } = project.state.settings.output;
  console.log(`\nWrote ${depthFormat} depths/${skyMask ? " and masks/" : ""} for ${project.state.captures.length} shots in ${project.root}`);
} else if (command === "compress-depths" && slug) {
  const project = Project.open(slug);
  const { files, before, after } = project.compressDepths((done, total) => process.stdout.write(`\rCompressing ${done}/${total}`));
  const mb = (bytes: number) => `${(bytes / 1e6).toFixed(0)} MB`;
  console.log(`\nCompressed ${files} depth_m/ files in ${project.root}: ${mb(before)} -> ${mb(after)}`);
} else {
  console.error("Usage:\n  bun src/cli.ts list\n  bun src/cli.ts rebuild <slug>\n  bun src/cli.ts rewrite-depths <slug>\n  bun src/cli.ts compress-depths <slug>");
  process.exit(1);
}
