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
        "precision highp float;uniform sampler2D source,sky,depth;uniform mat3 cameraToWorld,worldToSky;uniform vec2 imageSize,focalLength,principalPoint,depthAnchor;uniform float tolerance,overlay,horizon;uniform vec3 skyOffset;uniform bool hasDepth,hasDepthAnchor;varying vec2 v;const float PI=3.141592653589793;void main(){vec2 pixel=v*imageSize;vec3 cameraRay=normalize(vec3((pixel.x-principalPoint.x)/focalLength.x,(pixel.y-principalPoint.y)/focalLength.y,1));vec3 ray=normalize(worldToSky*(cameraToWorld*cameraRay)+skyOffset);float aboveHorizon=step(horizon,ray.y);float u=.5+atan(ray.x,-ray.z)/(2.0*PI);float w=.5+asin(clamp(ray.y,-1.,1.))/PI;vec3 a=texture2D(source,v).rgb,b=texture2D(sky,vec2(u,1.-w)).rgb,d=a-b;float l=dot(d,vec3(.3333333333));vec3 c=d-vec3(l);float e=sqrt(dot(c,c)+.1875*l*l)/1.73205080757;float rawDepth=texture2D(depth,v).r;float rawSky=1.-step(1./255.,rawDepth);float anchoredSky=1.-step(0.,dot(depthAnchor,vec2(rawDepth,1.)));float depthAllowsSky=hasDepth?max(rawSky,hasDepthAnchor?anchoredSky:0.):1.;float match=step(e,tolerance)*depthAllowsSky*aboveHorizon;float alpha=aboveHorizon*(tolerance<0.?depthAllowsSky:mix(overlay,1.,match));gl_FragColor=vec4(mix(b,vec3(1.,.02,.01),match),alpha);}",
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

      let total = 0;
      let count = 0;
      for (let y = 0; y < canvas.height; y += 16) {
        for (let x = 0; x < canvas.width; x += 16) {
          const sourceOffset = (y * canvas.width + x) * 4;
          const projectedOffset =
            ((canvas.height - 1 - y) * canvas.width + x) * 4;
          if (projected[projectedOffset + 3] < 128) continue;
          for (let channel = 0; channel < 3; channel++) {
            const difference =
              (pixels[sourceOffset + channel] -
                projected[projectedOffset + channel]) /
              255;
            total += difference * difference;
            count++;
          }
        }
      }
      return total / count;
    };
    const rotations = ["yaw", "pitch", "roll"];

    button.disabled = true;
    status.textContent = "Optimizing selected frame…";
    console.debug("Skybox auto-find started", {
      frame: activeImage.name,
      yaw: Number($("yaw").value),
      pitch: Number($("pitch").value),
      roll: Number($("roll").value),
    });
    if ($("rotation-lock").getAttribute("aria-pressed") !== "true") {
      let bestYaw = Number($("yaw").value);
      let bestLoss = Infinity;
      for (let yaw = -180; yaw <= 180; yaw += 5) {
        $("yaw").value = yaw;
        const yawLoss = loss();
        if (yawLoss < bestLoss) {
          bestYaw = yaw;
          bestLoss = yawLoss;
        }
      }
      $("yaw").value = bestYaw;
      console.debug("Skybox auto-find yaw seed", {
        yaw: bestYaw,
        loss: bestLoss,
      });
    }

    for (let iteration = 0; iteration < 128; iteration++) {
      const currentLoss = loss();
      console.debug("Skybox auto-find iteration", iteration + 1, {
        loss: currentLoss,
      });
      const optimizeKeys = [
        ...($("rotation-lock").getAttribute("aria-pressed") === "true"
          ? []
          : rotations),
        ...($("position-lock").getAttribute("aria-pressed") === "true"
          ? []
          : ["x", "y", "z"]),
      ];
      for (const key of optimizeKeys) {
        const input = $(key);
        const isOffset = ["x", "y", "z"].includes(key);
        const value = Number(input.value);
        const step = isOffset ? 0.001 : 0.25;
        input.value = value + step;
        const positive = loss();
        input.value = value - step;
        const negative = loss();
        const gradient = (positive - negative) / (2 * step);
        const update = Math.max(
          isOffset ? -0.005 : -8,
          Math.min(isOffset ? 0.005 : 8, gradient * (isOffset ? 0.05 : 12)),
        );
        input.value = value - update;
        console.debug("Skybox auto-find axis", {
          iteration: iteration + 1,
          axis: key,
          positive,
          negative,
          gradient,
          update,
          value: Number(input.value),
        });
      }
    }

    console.debug("Skybox auto-find finished", {
      yaw: Number($("yaw").value),
      pitch: Number($("pitch").value),
      roll: Number($("roll").value),
      loss: loss(),
    });
    for (const key of controls) {
      $(key).dispatchEvent(new Event("input", { bubbles: true }));
    }
    button.disabled = false;
    status.textContent = "Auto-find complete for " + activeImage.name;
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
      }),
    });
    if (!response.ok) {
      button.disabled = false;
      status.textContent = await response.text();
    }
  });
  await selectFrame();
})();
