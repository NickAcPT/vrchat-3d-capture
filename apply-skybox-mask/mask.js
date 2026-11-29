const loadImage = (url) => new Promise((resolve, reject) => {
  const image = new Image();
  image.onload = () => resolve(image);
  image.onerror = () => reject(new Error(`Could not load ${url}`));
  image.src = url;
});
const multiply3 = (a, b) => [
  a[0] * b[0] + a[1] * b[3] + a[2] * b[6], a[0] * b[1] + a[1] * b[4] + a[2] * b[7], a[0] * b[2] + a[1] * b[5] + a[2] * b[8],
  a[3] * b[0] + a[4] * b[3] + a[5] * b[6], a[3] * b[1] + a[4] * b[4] + a[5] * b[7], a[3] * b[2] + a[4] * b[5] + a[5] * b[8],
  a[6] * b[0] + a[7] * b[3] + a[8] * b[6], a[6] * b[1] + a[7] * b[4] + a[8] * b[7], a[6] * b[2] + a[7] * b[5] + a[8] * b[8],
];
const transpose3 = (m) => [m[0], m[3], m[6], m[1], m[4], m[7], m[2], m[5], m[8]];
const toColumnMajor = (m) => new Float32Array(transpose3(m));
const imageToDataUrl = async (canvas) => {
  const blob = await canvas.convertToBlob({ type: "image/png" });
  const bytes = new Uint8Array(await blob.arrayBuffer());
  let binary = "";
  for (let index = 0; index < bytes.length; index += 0x8000) binary += String.fromCharCode(...bytes.subarray(index, index + 0x8000));
  return "data:image/png;base64," + btoa(binary);
};
const worldToSkyMatrix = ({ pitch, yaw, roll }) => {
  const degrees = Math.PI / 180;
  const pitchRadians = pitch * degrees;
  const yawRadians = yaw * degrees;
  const rollRadians = roll * degrees;
  const rx = [1, 0, 0, 0, Math.cos(pitchRadians), -Math.sin(pitchRadians), 0, Math.sin(pitchRadians), Math.cos(pitchRadians)];
  const ry = [Math.cos(yawRadians), 0, Math.sin(yawRadians), 0, 1, 0, -Math.sin(yawRadians), 0, Math.cos(yawRadians)];
  const rz = [Math.cos(rollRadians), -Math.sin(rollRadians), 0, Math.sin(rollRadians), Math.cos(rollRadians), 0, 0, 0, 1];
  return transpose3(multiply3(multiply3(ry, rx), rz));
};
const compileShader = (gl, type, source) => {
  const shader = gl.createShader(type);
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader) || "WebGL shader compilation failed.");
  return shader;
};
const createProgram = (gl) => {
  const vertexSource = [
    "attribute vec2 aPosition;",
    "varying vec2 vUv;",
    "void main() {",
    "  vUv = vec2((aPosition.x + 1.0) * 0.5, (1.0 - aPosition.y) * 0.5);",
    "  gl_Position = vec4(aPosition, 0.0, 1.0);",
    "}",
  ].join("\n");
  const fragmentSource = [
    "precision highp float;",
    "uniform sampler2D uSource;",
    "uniform sampler2D uSky;",
    "uniform sampler2D uPriorMask;",
    "uniform sampler2D uDepth;",
    "uniform mat3 uCameraToWorld;",
    "uniform mat3 uWorldToSky;",
    "uniform vec3 uSkyOffset;",
    "uniform vec2 uImageSize;",
    "uniform vec2 uFocalLength;",
    "uniform vec2 uPrincipalPoint;",
    "uniform float uTolerance;",
    "uniform float uHorizon;",
    "uniform vec2 uDepthAnchor;",
    "uniform bool uHasDepth;",
    "uniform bool uHasDepthAnchor;",
    "uniform bool uCleanup;",
    "uniform bool uStatisticsPass;",
    "varying vec2 vUv;",
    "const float PI = 3.141592653589793;",
    "float skyMatchAt(vec2 uv) {",
    "  vec2 pixel = uv * uImageSize;",
    "  vec3 cameraRay = normalize(vec3((pixel.x - uPrincipalPoint.x) / uFocalLength.x, (pixel.y - uPrincipalPoint.y) / uFocalLength.y, 1.0));",
    "  vec3 skyRay = normalize(uWorldToSky * (uCameraToWorld * cameraRay) + uSkyOffset);",
    "  float aboveSkyHorizon = step(uHorizon, skyRay.y);",
    "  float skyU = 0.5 + atan(skyRay.x, -skyRay.z) / (2.0 * PI);",
    "  float skyV = 0.5 + asin(clamp(skyRay.y, -1.0, 1.0)) / PI;",
    "  vec3 colorDifference = texture2D(uSource, uv).rgb - texture2D(uSky, vec2(skyU, 1.0 - skyV)).rgb;",
    "  float luminanceDifference = dot(colorDifference, vec3(0.3333333333));",
    "  vec3 chromaDifference = colorDifference - vec3(luminanceDifference);",
    "  float skyDifference = sqrt(dot(chromaDifference, chromaDifference) + 0.1875 * luminanceDifference * luminanceDifference) / 1.73205080757;",
    "  float rawDepth = texture2D(uDepth, uv).r;",
    "  float rawSky = 1.0 - step(1.0 / 255.0, rawDepth);",
    "  float anchoredSky = 1.0 - step(0.0, dot(uDepthAnchor, vec2(rawDepth, 1.0)));",
    "  float depthAllowsSky = uHasDepth ? max(rawSky, uHasDepthAnchor ? anchoredSky : 0.0) : 1.0;",
    "  return step(skyDifference, uTolerance) * depthAllowsSky * aboveSkyHorizon;",
    "}",
    "void main() {",
    "  float skyMatch = skyMatchAt(vUv);",
    "  if (uCleanup && skyMatch > 0.5) {",
    "    vec2 texel = vec2(1.0) / uImageSize;",
    "    float neighbors =",
    "      (vUv.x > texel.x ? skyMatchAt(vUv - vec2(texel.x, 0.0)) : 0.0) +",
    "      (vUv.x < 1.0 - texel.x ? skyMatchAt(vUv + vec2(texel.x, 0.0)) : 0.0) +",
    "      (vUv.y > texel.y ? skyMatchAt(vUv - vec2(0.0, texel.y)) : 0.0) +",
    "      (vUv.y < 1.0 - texel.y ? skyMatchAt(vUv + vec2(0.0, texel.y)) : 0.0);",
    "    skyMatch *= step(1.5, neighbors);",
    "  }",
    "  float retained = skyMatch > 0.5 ? 0.50196078431 : texture2D(uPriorMask, vUv).r;",
    "  gl_FragColor = uStatisticsPass ? vec4(retained, skyMatch, 0.0, 1.0) : vec4(vec3(retained), 1.0);",
    "}",
  ].join("\n");
  const program = gl.createProgram();
  gl.attachShader(program, compileShader(gl, gl.VERTEX_SHADER, vertexSource));
  gl.attachShader(program, compileShader(gl, gl.FRAGMENT_SHADER, fragmentSource));
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program) || "WebGL shader linking failed.");
  return program;
};
const uploadTexture = (gl, texture, source, repeatX) => {
  gl.bindTexture(gl.TEXTURE_2D, texture);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, repeatX ? gl.REPEAT : gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, source);
};
const combinePriorMasks = async (maskUrls, width, height) => {
  if (!maskUrls.length) return null;
  const masks = await Promise.all(maskUrls.map(loadImage));
  const canvas = new OffscreenCanvas(width, height);
  const context = canvas.getContext("2d", { willReadFrequently: true });
  if (masks[0].naturalWidth !== width || masks[0].naturalHeight !== height) throw new Error(`Existing mask dimensions ${masks[0].naturalWidth}x${masks[0].naturalHeight} do not match ${width}x${height}`);
  context.drawImage(masks[0], 0, 0);
  let combined = context.getImageData(0, 0, width, height);
  for (let index = 1; index < masks.length; index++) {
    const mask = masks[index];
    if (mask.naturalWidth !== width || mask.naturalHeight !== height) throw new Error(`Existing mask dimensions ${mask.naturalWidth}x${mask.naturalHeight} do not match ${width}x${height}`);
    const next = new OffscreenCanvas(width, height);
    const nextContext = next.getContext("2d", { willReadFrequently: true });
    nextContext.drawImage(mask, 0, 0);
    const pixels = nextContext.getImageData(0, 0, width, height).data;
    for (let offset = 0; offset < combined.data.length; offset += 4) combined.data[offset] = Math.min(combined.data[offset], pixels[offset]);
  }
  context.putImageData(combined, 0, 0);
  return canvas;
};
window.skyboxMaskReady = (async () => {
const skyImage = await loadImage("/asset/skybox");
const canvas = new OffscreenCanvas(1, 1);
const gl = canvas.getContext("webgl", { alpha: false, preserveDrawingBuffer: true });
if (!gl) throw new Error("WebGL is unavailable. A GPU-capable Chrome WebView is required.");
const program = createProgram(gl);
const positionBuffer = gl.createBuffer();
gl.bindBuffer(gl.ARRAY_BUFFER, positionBuffer);
gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, -1, 1, 1, -1, 1, 1]), gl.STATIC_DRAW);
const locations = {
  position: gl.getAttribLocation(program, "aPosition"),
  source: gl.getUniformLocation(program, "uSource"),
  sky: gl.getUniformLocation(program, "uSky"),
  priorMask: gl.getUniformLocation(program, "uPriorMask"),
  depth: gl.getUniformLocation(program, "uDepth"),
  cameraToWorld: gl.getUniformLocation(program, "uCameraToWorld"),
  worldToSky: gl.getUniformLocation(program, "uWorldToSky"),
  skyOffset: gl.getUniformLocation(program, "uSkyOffset"),
  imageSize: gl.getUniformLocation(program, "uImageSize"),
  focalLength: gl.getUniformLocation(program, "uFocalLength"),
  principalPoint: gl.getUniformLocation(program, "uPrincipalPoint"),
  tolerance: gl.getUniformLocation(program, "uTolerance"),
  horizon: gl.getUniformLocation(program, "uHorizon"),
  depthAnchor: gl.getUniformLocation(program, "uDepthAnchor"),
  hasDepth: gl.getUniformLocation(program, "uHasDepth"),
  hasDepthAnchor: gl.getUniformLocation(program, "uHasDepthAnchor"),
  statisticsPass: gl.getUniformLocation(program, "uStatisticsPass"),
  cleanup: gl.getUniformLocation(program, "uCleanup"),
};
const sourceTexture = gl.createTexture();
const skyTexture = gl.createTexture();
const priorMaskTexture = gl.createTexture();
const depthTexture = gl.createTexture();
gl.bindTexture(gl.TEXTURE_2D, depthTexture);
gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([0, 0, 0, 255]));
uploadTexture(gl, skyTexture, skyImage, true);
window.applySkyboxMask = async (task) => {
  const sourceImage = await loadImage(task.imageUrl);
  const depthImage = task.depthUrl ? await loadImage(task.depthUrl) : undefined;
  const { width, height } = task.calibration;
  if (sourceImage.naturalWidth !== width || sourceImage.naturalHeight !== height) throw new Error(`Image dimensions ${sourceImage.naturalWidth}x${sourceImage.naturalHeight} do not match ${width}x${height}`);
  if (depthImage && (depthImage.naturalWidth !== width || depthImage.naturalHeight !== height)) throw new Error(`Depth dimensions ${depthImage.naturalWidth}x${depthImage.naturalHeight} do not match ${width}x${height}`);
  const priorMask = await combinePriorMasks(task.maskUrls, width, height);
  if (priorMask) {
    uploadTexture(gl, priorMaskTexture, priorMask, false);
  } else {
    gl.bindTexture(gl.TEXTURE_2D, priorMaskTexture);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([255, 255, 255, 255]));
  }
  uploadTexture(gl, sourceTexture, sourceImage, false);
  if (depthImage) uploadTexture(gl, depthTexture, depthImage, false);
  const degrees = Math.PI / 180;
  const worldToSky = worldToSkyMatrix(task);
  canvas.width = width;
  canvas.height = height;
  gl.viewport(0, 0, width, height);
  gl.useProgram(program);
  gl.bindBuffer(gl.ARRAY_BUFFER, positionBuffer);
  gl.enableVertexAttribArray(locations.position);
  gl.vertexAttribPointer(locations.position, 2, gl.FLOAT, false, 0, 0);
  gl.activeTexture(gl.TEXTURE0);
  gl.uniform3f(locations.skyOffset, task.x, task.y, task.z);
  gl.bindTexture(gl.TEXTURE_2D, sourceTexture);
  gl.uniform1i(locations.source, 0);
  gl.activeTexture(gl.TEXTURE1);
  gl.bindTexture(gl.TEXTURE_2D, skyTexture);
  gl.uniform1i(locations.sky, 1);
  gl.activeTexture(gl.TEXTURE2);
  gl.bindTexture(gl.TEXTURE_2D, priorMaskTexture);
  gl.uniform1i(locations.priorMask, 2);
  gl.activeTexture(gl.TEXTURE3);
  gl.bindTexture(gl.TEXTURE_2D, depthTexture);
  gl.uniform1i(locations.depth, 3);
  gl.uniformMatrix3fv(locations.cameraToWorld, false, toColumnMajor(task.cameraToThreeWorld));
  gl.uniformMatrix3fv(locations.worldToSky, false, toColumnMajor(worldToSky));
  gl.uniform2f(locations.imageSize, width, height);
  gl.uniform2f(locations.focalLength, task.calibration.fx, task.calibration.fy);
  gl.uniform2f(locations.principalPoint, task.calibration.cx, task.calibration.cy);
  gl.uniform1f(locations.tolerance, task.tolerance);
  gl.uniform1f(locations.horizon, Math.sin(task.horizon * degrees));
  gl.uniform2f(locations.depthAnchor, task.depthAnchor?.scale ?? 0, task.depthAnchor?.shift ?? 0);
  gl.uniform1i(locations.hasDepth, depthImage ? 1 : 0);
  gl.uniform1i(locations.statisticsPass, 1);
  gl.uniform1i(locations.hasDepthAnchor, task.depthAnchor ? 1 : 0);
  gl.uniform1i(locations.cleanup, task.cleanup ? 1 : 0);
  gl.drawArrays(gl.TRIANGLES, 0, 6);
  gl.finish();
  const statistics = new Uint8Array(width * height * 4);
  gl.readPixels(0, 0, width, height, gl.RGBA, gl.UNSIGNED_BYTE, statistics);
  let skyMaskedPixels = 0;
  let mergedMaskedPixels = 0;
  for (let offset = 0; offset < statistics.length; offset += 4) {
    if (statistics[offset + 1] > 127) skyMaskedPixels++;
    if (statistics[offset] < 128) mergedMaskedPixels++;
  }
  gl.uniform1i(locations.statisticsPass, 0);
  gl.drawArrays(gl.TRIANGLES, 0, 6);
  gl.finish();
  return {
    dataUrl: await imageToDataUrl(canvas),
    skyMaskedPixels,
    mergedMaskedPixels,
    pixels: width * height,
  };
};
window.renderSkybox = async (task) => {
  const width = skyImage.naturalWidth;
  const height = skyImage.naturalHeight;
  if (width !== height * 2) throw new Error(`Skybox must be equirectangular (2:1), received ${width}x${height}.`);
  const sourceCanvas = new OffscreenCanvas(width, height);
  const sourceContext = sourceCanvas.getContext("2d", { willReadFrequently: true });
  sourceContext.drawImage(skyImage, 0, 0);
  const source = sourceContext.getImageData(0, 0, width, height).data;
  const output = new OffscreenCanvas(width, height);
  const outputContext = output.getContext("2d", { willReadFrequently: true });
  const pixels = outputContext.createImageData(width, height);
  const worldToSky = worldToSkyMatrix(task);
  for (let y = 0; y < height; y++) {
    const latitude = Math.PI / 2 - (y + 0.5) * Math.PI / height;
    const cosLatitude = Math.cos(latitude);
    for (let x = 0; x < width; x++) {
      const longitude = (x + 0.5) * Math.PI * 2 / width - Math.PI;
      const rayX = Math.sin(longitude) * cosLatitude;
      const rayY = Math.sin(latitude);
      const rayZ = -Math.cos(longitude) * cosLatitude;
      let skyX = worldToSky[0] * rayX + worldToSky[1] * rayY + worldToSky[2] * rayZ + task.x;
      let skyY = worldToSky[3] * rayX + worldToSky[4] * rayY + worldToSky[5] * rayZ + task.y;
      let skyZ = worldToSky[6] * rayX + worldToSky[7] * rayY + worldToSky[8] * rayZ + task.z;
      const magnitude = Math.hypot(skyX, skyY, skyZ);
      skyX /= magnitude;
      skyY /= magnitude;
      skyZ /= magnitude;
      const skyU = 0.5 + Math.atan2(skyX, -skyZ) / (2 * Math.PI);
      const skyV = 0.5 + Math.asin(Math.max(-1, Math.min(1, skyY))) / Math.PI;
      const sourceX = Math.round(skyU * (width - 1)) % width;
      const sourceY = Math.round((1 - skyV) * (height - 1));
      const sourceOffset = (sourceY * width + sourceX) * 4;
      const outputOffset = (y * width + x) * 4;
      pixels.data[outputOffset] = source[sourceOffset];
      pixels.data[outputOffset + 1] = source[sourceOffset + 1];
      pixels.data[outputOffset + 2] = source[sourceOffset + 2];
      pixels.data[outputOffset + 3] = 255;
    }
  }
  outputContext.putImageData(pixels, 0, 0);
  return imageToDataUrl(output);
};
})();