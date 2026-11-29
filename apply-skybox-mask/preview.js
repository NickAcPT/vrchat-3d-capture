(async () => {
  const config = await fetch("/api/project").then((r) => r.json());
  const canvas = document.querySelector("#preview"),
    stage = document.createElement("div"),
    original = new Image();
  stage.style.cssText = "position:relative;width:min(100%,1100px)";
  original.style.cssText =
    "display:block;width:100%;height:100%;object-fit:contain";
  canvas.replaceWith(stage);
  stage.append(original, canvas);
  canvas.style.cssText =
    "position:absolute;inset:0;width:100%;height:100%;background:transparent";
  const gl = canvas.getContext("webgl", {
    alpha: true,
    premultipliedAlpha: false,
  });
  const status = document.querySelector("#status");
  if (!gl) throw new Error("WebGL is unavailable in this browser.");
  const $ = (id) => document.querySelector("#" + id);
  $("tolerance").max = "1";
  $("tolerance").step = "0.01";
  const controls = ["tolerance", "horizon", "yaw", "pitch", "roll", "x", "y", "z"];
  for (const key of controls) {
    const input = $(key);
    input.value = config.settings[key];
    input.nextElementSibling.value =
        key === "tolerance"
          ? Number(input.value).toFixed(2)
          : ["x", "y", "z"].includes(key)
            ? Number(input.value).toFixed(3)
            : Number(input.value).toFixed(1) + "°";
  }
  const overlay = $("overlay");
  const cleanup = $("cleanup");
  cleanup.checked = config.settings.cleanup;
  cleanup.addEventListener("change", () => draw());
  for (const id of ["rotation-lock", "position-lock"]) {
    const button = $(id);
    button.addEventListener("click", () => {
      const locked = button.getAttribute("aria-pressed") !== "true";
      button.setAttribute("aria-pressed", String(locked));
      button.textContent = `${id === "rotation-lock" ? "Rotation" : "Position"}: ${locked ? "locked" : "unlocked"}`;
    });
  }
  overlay.addEventListener("input", () => {
    overlay.nextElementSibling.value = overlay.value + "%";
    draw();
  });
  const multiply = (a, b) => [
    a[0] * b[0] + a[1] * b[3] + a[2] * b[6],
    a[0] * b[1] + a[1] * b[4] + a[2] * b[7],
    a[0] * b[2] + a[1] * b[5] + a[2] * b[8],
    a[3] * b[0] + a[4] * b[3] + a[5] * b[6],
    a[3] * b[1] + a[4] * b[4] + a[5] * b[7],
    a[3] * b[2] + a[4] * b[5] + a[5] * b[8],
    a[6] * b[0] + a[7] * b[3] + a[8] * b[6],
    a[6] * b[1] + a[7] * b[4] + a[8] * b[7],
    a[6] * b[2] + a[7] * b[5] + a[8] * b[8],
  ];
  const transpose = (m) => [
    m[0],
    m[3],
    m[6],
    m[1],
    m[4],
    m[7],
    m[2],
    m[5],
    m[8],
  ];
  const column = (m) => new Float32Array(transpose(m));
  const compile = (type, source) => {
    const s = gl.createShader(type);
    gl.shaderSource(s, source);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS))
      throw new Error(gl.getShaderInfoLog(s));
    return s;
  };
  const program = gl.createProgram();
  gl.attachShader(
    program,
    compile(
      gl.VERTEX_SHADER,
      [
        "attribute vec2 p;varying vec2 v;void main(){v=vec2((p.x+1.0)*.5,(1.0-p.y)*.5);gl_Position=vec4(p,0,1);}",
      ].join(""),
    ),
  );
  gl.attachShader(
    program,
    compile(
      gl.FRAGMENT_SHADER,
      [
        "precision highp float;uniform sampler2D source,sky,depth;uniform mat3 cameraToWorld,worldToSky;uniform vec2 imageSize,focalLength,principalPoint,depthAnchor;uniform float tolerance,overlay,horizon;uniform vec3 skyOffset;uniform bool hasDepth,hasDepthAnchor,cleanup;varying vec2 v;const float PI=3.141592653589793;",
        "float matchAt(vec2 uv){vec2 pixel=uv*imageSize;vec3 cameraRay=normalize(vec3((pixel.x-principalPoint.x)/focalLength.x,(pixel.y-principalPoint.y)/focalLength.y,1));vec3 ray=normalize(worldToSky*(cameraToWorld*cameraRay)+skyOffset);float aboveHorizon=step(horizon,ray.y);float u=.5+atan(ray.x,-ray.z)/(2.0*PI);float w=.5+asin(clamp(ray.y,-1.,1.))/PI;vec3 d=texture2D(source,uv).rgb-texture2D(sky,vec2(u,1.-w)).rgb;float l=dot(d,vec3(.3333333333));vec3 c=d-vec3(l);float e=sqrt(dot(c,c)+.1875*l*l)/1.73205080757;float rawDepth=texture2D(depth,uv).r;float rawSky=1.-step(1./255.,rawDepth);float anchoredSky=1.-step(0.,dot(depthAnchor,vec2(rawDepth,1.)));float depthAllowsSky=hasDepth?max(rawSky,hasDepthAnchor?anchoredSky:0.):1.;return step(e,tolerance)*depthAllowsSky*aboveHorizon;}",
        "void main(){vec2 pixel=v*imageSize;vec3 cameraRay=normalize(vec3((pixel.x-principalPoint.x)/focalLength.x,(pixel.y-principalPoint.y)/focalLength.y,1));vec3 ray=normalize(worldToSky*(cameraToWorld*cameraRay)+skyOffset);float aboveHorizon=step(horizon,ray.y);float u=.5+atan(ray.x,-ray.z)/(2.0*PI);float w=.5+asin(clamp(ray.y,-1.,1.))/PI;vec3 b=texture2D(sky,vec2(u,1.-w)).rgb;float rawDepth=texture2D(depth,v).r;float rawSky=1.-step(1./255.,rawDepth);float anchoredSky=1.-step(0.,dot(depthAnchor,vec2(rawDepth,1.)));float depthAllowsSky=hasDepth?max(rawSky,hasDepthAnchor?anchoredSky:0.):1.;float match=matchAt(v);if(cleanup&&match>.5){vec2 texel=vec2(1.)/imageSize;float neighbors=(v.x>texel.x?matchAt(v-vec2(texel.x,0.)):0.)+(v.x<1.-texel.x?matchAt(v+vec2(texel.x,0.)):0.)+(v.y>texel.y?matchAt(v-vec2(0.,texel.y)):0.)+(v.y<1.-texel.y?matchAt(v+vec2(0.,texel.y)):0.);match*=step(1.5,neighbors);}float alpha=aboveHorizon*(tolerance<0.?depthAllowsSky:mix(overlay,1.,match));gl_FragColor=vec4(mix(b,vec3(1.,.02,.01),match),alpha);}",
      ].join(""),
    ),
  );
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS))
    throw new Error(gl.getProgramInfoLog(program));
  const locations = {
    p: gl.getAttribLocation(program, "p"),
    source: gl.getUniformLocation(program, "source"),
    sky: gl.getUniformLocation(program, "sky"),
    depth: gl.getUniformLocation(program, "depth"),
    cameraToWorld: gl.getUniformLocation(program, "cameraToWorld"),
    worldToSky: gl.getUniformLocation(program, "worldToSky"),
    imageSize: gl.getUniformLocation(program, "imageSize"),
    focalLength: gl.getUniformLocation(program, "focalLength"),
    principalPoint: gl.getUniformLocation(program, "principalPoint"),
    tolerance: gl.getUniformLocation(program, "tolerance"),
    horizon: gl.getUniformLocation(program, "horizon"),
    overlay: gl.getUniformLocation(program, "overlay"),
    skyOffset: gl.getUniformLocation(program, "skyOffset"),
    depthAnchor: gl.getUniformLocation(program, "depthAnchor"),
    hasDepth: gl.getUniformLocation(program, "hasDepth"),
    hasDepthAnchor: gl.getUniformLocation(program, "hasDepthAnchor"),
    cleanup: gl.getUniformLocation(program, "cleanup"),
  };
  const buffer = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
  gl.bufferData(
    gl.ARRAY_BUFFER,
    new Float32Array([-1, -1, 1, -1, -1, 1, -1, 1, 1, -1, 1, 1]),
    gl.STATIC_DRAW,
  );
  const texture = (repeatX) => {
    const t = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(
      gl.TEXTURE_2D,
      gl.TEXTURE_WRAP_S,
      repeatX ? gl.REPEAT : gl.CLAMP_TO_EDGE,
    );
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    return t;
  };
  const sourceTexture = texture(false),
    skyTexture = texture(true),
    depthTexture = texture(false);
  const load = (url) =>
    new Promise((resolve, reject) => {
      const image = new Image();
      image.onload = () => resolve(image);
      image.onerror = reject;
      image.src = url;
    });
  const upload = (t, image) => {
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, image);
  };
  upload(skyTexture, await load("/asset/skybox"));
  gl.bindTexture(gl.TEXTURE_2D, depthTexture);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([0, 0, 0, 255]));
  const frame = $("frame");
  config.images.forEach((image, index) =>
    frame.add(
      new Option(
        index + 1 + "/" + config.images.length + " " + image.name,
        index,
      ),
    ),
  );
  let activeImage;
  const draw = () => {
    if (!activeImage) return;
    const c = activeImage.calibration,
      deg = Math.PI / 180,
      p = Number($("pitch").value) * deg,
      y = Number($("yaw").value) * deg,
      r = Number($("roll").value) * deg,
      rx = [1, 0, 0, 0, Math.cos(p), -Math.sin(p), 0, Math.sin(p), Math.cos(p)],
      ry = [Math.cos(y), 0, Math.sin(y), 0, 1, 0, -Math.sin(y), 0, Math.cos(y)],
      rz = [Math.cos(r), -Math.sin(r), 0, Math.sin(r), Math.cos(r), 0, 0, 0, 1],
      worldToSky = transpose(multiply(multiply(ry, rx), rz));
    stage.style.aspectRatio = c.width + "/" + c.height;
    canvas.width = Math.min(1100, c.width);
    canvas.height = Math.round((canvas.width * c.height) / c.width);
    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.useProgram(program);
    gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
    gl.enableVertexAttribArray(locations.p);
    gl.vertexAttribPointer(locations.p, 2, gl.FLOAT, false, 0, 0);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, sourceTexture);
    gl.uniform1i(locations.source, 0);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, skyTexture);
    gl.uniform1i(locations.sky, 1);
    gl.activeTexture(gl.TEXTURE2);
    gl.bindTexture(gl.TEXTURE_2D, depthTexture);
    gl.uniform1i(locations.depth, 2);
    gl.uniformMatrix3fv(
      locations.cameraToWorld,
      false,
      column(activeImage.cameraToThreeWorld),
    );
    gl.uniformMatrix3fv(locations.worldToSky, false, column(worldToSky));
    gl.uniform2f(locations.imageSize, c.width, c.height);
    gl.uniform2f(locations.focalLength, c.fx, c.fy);
    gl.uniform2f(locations.principalPoint, c.cx, c.cy);
    gl.uniform1f(locations.tolerance, Number($("tolerance").value));
    gl.uniform1f(locations.horizon, Math.sin(Number($("horizon").value) * deg));
    gl.uniform1f(locations.overlay, Number(overlay.value) / 100);
    gl.uniform2f(locations.depthAnchor, activeImage.depthAnchor?.scale ?? 0, activeImage.depthAnchor?.shift ?? 0);
    gl.uniform1i(locations.hasDepth, activeImage.hasDepth ? 1 : 0);
    gl.uniform1i(locations.hasDepthAnchor, activeImage.depthAnchor ? 1 : 0);
    gl.uniform1i(locations.cleanup, cleanup.checked ? 1 : 0);
    gl.uniform3f(
      locations.skyOffset,
      Number($("x").value),
      Number($("y").value),
      Number($("z").value),
    );
    gl.drawArrays(gl.TRIANGLES, 0, 6);
  };
  const optimize = () => {
    const button = $("auto");
    const source = new OffscreenCanvas(canvas.width, canvas.height);
    const context = source.getContext("2d", { willReadFrequently: true });
    context.drawImage(original, 0, 0, canvas.width, canvas.height);

    const pixels = context.getImageData(0, 0, canvas.width, canvas.height).data;
    const projected = new Uint8Array(canvas.width * canvas.height * 4);
    const errors = [];
    const loss = () => {
      draw();
      gl.uniform1f(locations.tolerance, -1);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
      gl.readPixels(
        0,
        0,
        canvas.width,
        canvas.height,
        gl.RGBA,
        gl.UNSIGNED_BYTE,
        projected,
      );

      errors.length = 0;
      for (let y = 8; y < canvas.height; y += 16) {
        for (let x = 8; x < canvas.width; x += 16) {
          const sourceOffset = (y * canvas.width + x) * 4;
          const projectedOffset =
            ((canvas.height - 1 - y) * canvas.width + x) * 4;
          if (projected[projectedOffset + 3] < 128) continue;
          const red = (pixels[sourceOffset] - projected[projectedOffset]) / 255;
          const green = (pixels[sourceOffset + 1] - projected[projectedOffset + 1]) / 255;
          const blue = (pixels[sourceOffset + 2] - projected[projectedOffset + 2]) / 255;
          errors.push(red * red + green * green + blue * blue);
        }
      }
      if (errors.length < 64) return Infinity;

      // Foreground pixels cannot be explained by the skybox.  Scoring the best
      // matching portion makes the objective track the visible sky instead of
      // steering the rotation toward a large foreground object.
      errors.sort((a, b) => a - b);
      const count = Math.max(64, Math.ceil(errors.length * 0.4));
      let total = 0;
      for (let index = 0; index < count; index++) total += errors[index];
      return total / count;
    };
    const rotationLocked = $("rotation-lock").getAttribute("aria-pressed") === "true";
    const positionLocked = $("position-lock").getAttribute("aria-pressed") === "true";
    const optimizeKeys = [
      ...(rotationLocked ? [] : ["yaw", "pitch", "roll"]),
      ...(positionLocked ? [] : ["x", "y", "z"]),
    ];
    const steps = {
      yaw: [8, 2, 0.5, 0.1],
      pitch: [4, 1, 0.25, 0.05],
      roll: [4, 1, 0.25, 0.05],
      x: [0.01, 0.002, 0.0005, 0.0001],
      y: [0.01, 0.002, 0.0005, 0.0001],
      z: [0.01, 0.002, 0.0005, 0.0001],
    };
    const restore = (values) => {
      for (const [key, value] of Object.entries(values)) $(key).value = value;
    };
    const snapshot = () =>
      Object.fromEntries(optimizeKeys.map((key) => [key, Number($(key).value)]));
    const isBetter = (candidate, current) =>
      Number.isFinite(candidate) && candidate < current * (1 - 1e-5);

    button.disabled = true;
    status.textContent = "Optimizing selected frame…";
    const initial = snapshot();
    let best = initial;
    let bestLoss = loss();
    const initialLoss = bestLoss;
    console.debug("Skybox auto-find started", {
      frame: activeImage.name,
      ...initial,
      loss: bestLoss,
    });
    try {
      if (!Number.isFinite(bestLoss)) {
        throw new Error("Selected frame has too few visible sky samples to optimize.");
      }

      if (!rotationLocked) {
        for (let yaw = -180; yaw < 180; yaw += 10) {
          $("yaw").value = yaw;
          const candidateLoss = loss();
          if (isBetter(candidateLoss, bestLoss)) {
            best = { ...best, yaw: Number($("yaw").value) };
            bestLoss = candidateLoss;
          }
        }
        restore(best);
        console.debug("Skybox auto-find yaw seed", {
          yaw: best.yaw,
          loss: bestLoss,
        });
      }

      for (const key of optimizeKeys) {
        for (const step of steps[key]) {
          for (let pass = 0; pass < 6; pass++) {
            const value = Number($(key).value);
            let direction = 0;
            let axisBestLoss = bestLoss;
            for (const candidate of [value - step, value + step]) {
              $(key).value = candidate;
              const candidateLoss = loss();
              if (isBetter(candidateLoss, axisBestLoss)) {
                axisBestLoss = candidateLoss;
                direction = candidate < value ? -1 : 1;
              }
            }
            $(key).value = value;
            if (!direction) break;

            $(key).value = value + direction * step;
            best = { ...best, [key]: Number($(key).value) };
            bestLoss = axisBestLoss;
          }
        }
      }
      restore(best);
      const improved = isBetter(bestLoss, initialLoss);
      console.debug("Skybox auto-find finished", {
        ...best,
        loss: bestLoss,
        improved,
      });
      status.textContent = improved
        ? "Auto-find complete for " + activeImage.name
        : "Current settings already match this frame best";
    } catch (error) {
      restore(initial);
      status.textContent = (error instanceof Error ? error.message : String(error));
      console.error("Skybox auto-find failed", error);
    } finally {
      for (const key of controls) {
        $(key).dispatchEvent(new Event("input", { bubbles: true }));
      }
      button.disabled = false;
    }
  };
  $("auto").addEventListener("click", optimize);
  const selectFrame = async () => {
    const index = Number(frame.value);
    activeImage = config.images[index];
    status.textContent = "Loading " + activeImage.name + "…";
    const image = await load("/asset/image/" + index);
    const depthImage = activeImage.hasDepth
      ? await load("/asset/depth/" + index)
      : undefined;
    if (depthImage && (depthImage.naturalWidth !== activeImage.calibration.width || depthImage.naturalHeight !== activeImage.calibration.height)) {
      throw new Error(`Depth dimensions ${depthImage.naturalWidth}x${depthImage.naturalHeight} do not match ${activeImage.calibration.width}x${activeImage.calibration.height}`);
    }
    original.src = image.src;
    upload(sourceTexture, image);
    if (depthImage) upload(depthTexture, depthImage);
    draw();
    status.textContent = "Previewing " + activeImage.name;
  };
  for (const key of controls)
    $(key).addEventListener("input", () => {
      $(key).nextElementSibling.value =
        key === "tolerance"
          ? Number($(key).value).toFixed(2)
          : ["x", "y", "z"].includes(key)
            ? Number($(key).value).toFixed(3)
            : Number($(key).value).toFixed(1) + "°";
      draw();
    });
  for (const button of document.querySelectorAll("[data-reset]")) {
    button.addEventListener("click", () => {
      const input = $(button.dataset.reset);
      input.value = config.settings[button.dataset.reset];
      input.dispatchEvent(new Event("input", { bubbles: true }));
    });
  }
  frame.addEventListener("change", selectFrame);
  $("confirm").addEventListener("click", async () => {
    const button = $("confirm");
    button.disabled = true;
    status.textContent = "Applying submitted settings to all images…";
    const response = await fetch("/api/confirm", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        tolerance: Number($("tolerance").value),
        yaw: Number($("yaw").value),
        pitch: Number($("pitch").value),
        roll: Number($("roll").value),
        x: Number($("x").value),
        y: Number($("y").value),
        z: Number($("z").value),
        horizon: Number($("horizon").value),
        cleanup: cleanup.checked,
      }),
    });
    if (!response.ok) {
      button.disabled = false;
      status.textContent = await response.text();
    }
  });
  await selectFrame();
})();
