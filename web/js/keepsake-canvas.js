/**
 * ShelterBoost Zero-Cost — client-side Canvas keepsake cards, shelter sponsor
 * cards, and conservative photo auto-enhance.
 *
 * Pure browser module: every function takes a caller-supplied HTMLCanvasElement.
 * No network calls, no external fonts, no EXIF metadata is ever written (the
 * PNG encoder only sees the rendered pixels the browser drew here).
 */

const KEEPSAKE_TEMPLATES = Object.freeze({
  "passing-spotlight": {
    label: "Passing the Spotlight",
    eyebrow: "Passing the spotlight",
    headline: "Sending a little light forward",
    caption: "A keepsake shared to help another shelter pet get noticed.",
    accent: "#d98b4a",
  },
  "best-friend": {
    label: "Best Friend",
    eyebrow: "Best friend",
    headline: "Always in my corner",
    caption: "Made in honour of a best friend, to help another get noticed.",
    accent: "#5c7a58",
  },
  "little-things": {
    label: "The Little Things",
    eyebrow: "The little things",
    headline: "The small moments stay",
    caption: "A keepsake for the little things, paired with a pet who needs a look.",
    accent: "#8a6c5c",
  },
});

const KEEPSAKE_FORMATS = Object.freeze({
  portrait: { width: 1080, height: 1350 },
  square: { width: 1080, height: 1080 },
});

function validateCanvas(canvas) {
  if (!canvas || typeof canvas.getContext !== "function") {
    throw new TypeError("a canvas-like object with getContext is required");
  }
  const ctx = canvas.getContext("2d");
  if (!ctx) {
    throw new Error("2D canvas context unavailable");
  }
  return ctx;
}

function resizeCanvas(canvas, width, height) {
  canvas.width = width;
  canvas.height = height;
}

function drawCoverImage(ctx, image, x, y, width, height) {
  if (!image) {
    ctx.fillStyle = "#e7dfd3";
    ctx.fillRect(x, y, width, height);
    ctx.fillStyle = "#1d6449";
    const cx = x + width / 2;
    const cy = y + height / 2 - 28;
    for (const [dx, dy, rx, ry, angle] of [
      [-66, -28, 17, 25, -0.5], [-26, -60, 19, 28, -0.2],
      [26, -60, 19, 28, 0.2], [66, -28, 17, 25, 0.5],
      [0, 14, 40, 43, 0], [-28, 34, 30, 26, 0], [28, 34, 30, 26, 0],
    ]) {
      ctx.beginPath();
      ctx.ellipse(cx + dx, cy + dy, rx, ry, angle, 0, 2 * Math.PI);
      ctx.fill();
    }
    ctx.font = "500 34px Georgia, serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText("Your pet’s photo", cx, cy + 116);
    return;
  }
  const sourceWidth = image.width || image.videoWidth || width;
  const sourceHeight = image.height || image.videoHeight || height;
  const scale = Math.max(width / sourceWidth, height / sourceHeight);
  const drawWidth = sourceWidth * scale;
  const drawHeight = sourceHeight * scale;
  const offsetX = x + (width - drawWidth) / 2;
  const offsetY = y + (height - drawHeight) / 2;
  ctx.drawImage(image, offsetX, offsetY, drawWidth, drawHeight);
}

function drawRoundedRect(ctx, x, y, width, height, radius) {
  const r = Math.min(radius, width / 2, height / 2);
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + width, y, x + width, y + height, r);
  ctx.arcTo(x + width, y + height, x, y + height, r);
  ctx.arcTo(x, y + height, x, y, r);
  ctx.arcTo(x, y, x + width, y, r);
  ctx.closePath();
}

function wrapText(ctx, text, x, y, maxWidth, lineHeight, maxLines = 4) {
  const words = String(text ?? "").split(/\s+/).filter(Boolean);
  let line = "";
  let lineCount = 0;
  for (const word of words) {
    const candidate = line.length === 0 ? word : `${line} ${word}`;
    if (ctx.measureText(candidate).width > maxWidth && line.length > 0) {
      ctx.fillText(line, x, y + lineCount * lineHeight, maxWidth);
      lineCount += 1;
      line = word;
      if (lineCount >= maxLines) {
        return lineCount;
      }
    } else {
      line = candidate;
    }
  }
  if (line.length > 0 && lineCount < maxLines) {
    ctx.fillText(line, x, y + lineCount * lineHeight, maxWidth);
    lineCount += 1;
  }
  return lineCount;
}

function isDemoPet(pet) {
  if (!pet || typeof pet !== "object") {
    return false;
  }
  if (pet.demo === true || pet.isDemo === true) {
    return true;
  }
  const id = String(pet.id ?? "");
  return /^SB-\d+$/i.test(id);
}

function currencySymbol(currency) {
  return String(currency ?? "RM").toUpperCase() === "USD" ? "$" : "RM";
}

function formatGoal(pet, currency) {
  const goal = Number(pet?.careGoalRm);
  if (!Number.isFinite(goal) || goal <= 0) {
    return null;
  }
  const symbol = currencySymbol(currency);
  const amount = symbol === "$" ? (goal / 4.45).toFixed(2) : goal.toFixed(0);
  const purpose = pet?.carePurpose ? String(pet.carePurpose) : "care";
  return `${symbol}${amount} · ${purpose}`;
}

function drawFooter(ctx, width, height, { tag, refCode, note }) {
  const pad = 64;
  const footerY = height - 96;
  ctx.fillStyle = "#3b3229";
  ctx.font = "500 24px Georgia, serif";
  ctx.textAlign = "left";
  ctx.textBaseline = "middle";
  if (refCode) {
    ctx.fillText(`Ref ${refCode}`, pad, footerY);
  }
  if (tag) {
    drawRoundedRect(ctx, width - pad - ctx.measureText(tag).width - 36, footerY - 26, ctx.measureText(tag).width + 36, 52, 26);
    ctx.fillStyle = "rgba(59, 50, 41, 0.08)";
    ctx.fill();
    ctx.fillStyle = "#3b3229";
    ctx.textAlign = "right";
    ctx.fillText(tag, width - pad - 18, footerY);
  }
  if (note) {
    ctx.fillStyle = "#645747";
    ctx.font = "400 20px Georgia, serif";
    ctx.textAlign = "center";
    ctx.fillText(note, width / 2, height - 42);
  }
}

/**
 * Render an editorial keepsake card pairing the owner's pet with a shelter
 * pet that needs visibility.
 *
 * @param {HTMLCanvasElement} canvas
 * @param {{ownerPhoto?: CanvasImageSource|null, ownerName?: string, ownerMemory?: string, shelterPet?: object|null, shelterPhoto?: CanvasImageSource|null, template?: string, format?: "portrait"|"square", currency?: string}} options
 * @returns {{width: number, height: number, template: string, format: string, dataUrl: string}}
 */
export function renderKeepsakeCard(canvas, options = {}) {
  const ctx = validateCanvas(canvas);
  const {
    ownerPhoto = null,
    ownerName = "Your pet",
    ownerMemory = "",
    shelterPet = null,
    shelterPhoto = null,
    template = "passing-spotlight",
    format = "portrait",
    currency = "RM",
  } = options || {};

  const chosenTemplate = KEEPSAKE_TEMPLATES[template] ? template : "passing-spotlight";
  const theme = KEEPSAKE_TEMPLATES[chosenTemplate];
  const chosenFormat = KEEPSAKE_FORMATS[format] ? format : "portrait";
  const { width, height } = KEEPSAKE_FORMATS[chosenFormat];
  resizeCanvas(canvas, width, height);

  ctx.fillStyle = "#f3ede4";
  ctx.fillRect(0, 0, width, height);

  ctx.fillStyle = theme.accent;
  ctx.fillRect(0, 0, width, 14);

  const pad = 64;
  ctx.fillStyle = "#3b3229";
  ctx.font = "600 24px Georgia, serif";
  ctx.textAlign = "left";
  ctx.textBaseline = "alphabetic";
  ctx.fillText(theme.eyebrow.toUpperCase(), pad, 92);

  ctx.font = "700 52px Georgia, serif";
  ctx.fillText(theme.headline, pad, 156);

  const photoTop = 196;
  const ownerBoxWidth = Math.round((width - pad * 2 - 32) * 0.5);
  const shelterBoxWidth = width - pad * 2 - ownerBoxWidth - 32;
  const photoHeight = Math.round(Math.min(height * 0.46, chosenFormat === "square" ? 460 : 560));

  ctx.save();
  drawRoundedRect(ctx, pad, photoTop, ownerBoxWidth, photoHeight, 28);
  ctx.clip();
  drawCoverImage(ctx, ownerPhoto, pad, photoTop, ownerBoxWidth, photoHeight);
  ctx.restore();

  ctx.save();
  drawRoundedRect(ctx, pad + ownerBoxWidth + 32, photoTop, shelterBoxWidth, photoHeight, 28);
  ctx.clip();
  drawCoverImage(ctx, shelterPhoto, pad + ownerBoxWidth + 32, photoTop, shelterBoxWidth, photoHeight);
  ctx.restore();

  ctx.fillStyle = "#3b3229";
  ctx.font = "600 30px Georgia, serif";
  ctx.textAlign = "left";
  ctx.fillText(String(ownerName).slice(0, 48), pad, photoTop + photoHeight + 52, ownerBoxWidth);

  ctx.font = "400 24px Georgia, serif";
  ctx.fillStyle = "#5f5548";
  if (ownerMemory) {
    wrapText(ctx, ownerMemory, pad, photoTop + photoHeight + 92, ownerBoxWidth, 32, 2);
  }

  const shelterY = photoTop + photoHeight + 52;
  if (shelterPet) {
    ctx.font = "600 28px Georgia, serif";
    ctx.fillStyle = "#3b3229";
    ctx.fillText(String(shelterPet.name ?? shelterPet.id ?? "Shelter pet").slice(0, 48), pad + ownerBoxWidth + 32, shelterY);
    const goal = formatGoal(shelterPet, currency);
    if (goal) {
      ctx.font = "400 23px Georgia, serif";
      ctx.fillStyle = "#5f5548";
      wrapText(ctx, goal, pad + ownerBoxWidth + 32, shelterY + 38, shelterBoxWidth, 30, 2);
    }
    if (isDemoPet(shelterPet)) {
      ctx.font = "600 21px Georgia, serif";
      ctx.fillStyle = "#80451f";
      ctx.fillText("Demo campaign · No payment collected", pad + ownerBoxWidth + 32, shelterY + 104);
    }
  }

  ctx.font = "italic 400 23px Georgia, serif";
  ctx.fillStyle = "#645747";
  ctx.textAlign = "left";
  wrapText(ctx, theme.caption, pad, height - 156, width - pad * 2, 30, 2);

  drawFooter(ctx, width, height, {
    refCode: shelterPet?.refCode ?? shelterPet?.id ?? null,
    tag: isDemoPet(shelterPet) ? "Demo campaign" : "Keepsake",
    note: "ShelterBoost Zero-Cost · Made on your device",
  });

  return { width, height, template: chosenTemplate, format: chosenFormat, dataUrl: canvas.toDataURL("image/png") };
}

/**
 * Render a WhatsApp/Instagram-ready sponsor card for one shelter pet.
 *
 * @param {HTMLCanvasElement} canvas
 * @param {{pet?: object|null, petPhoto?: CanvasImageSource|null, shelterName?: string, refCode?: string, currency?: string}} options
 * @returns {{width: number, height: number, refCode: string, dataUrl: string}}
 */
export function renderShelterSponsorCard(canvas, options = {}) {
  const ctx = validateCanvas(canvas);
  const { pet = null, petPhoto = null, shelterName = "", refCode = null, currency = "RM" } = options || {};
  const width = 1080;
  const height = 1350;
  resizeCanvas(canvas, width, height);

  ctx.fillStyle = "#f3ede4";
  ctx.fillRect(0, 0, width, height);

  const pad = 64;
  const photoTop = 196;
  const photoHeight = 700;
  ctx.save();
  drawRoundedRect(ctx, pad, photoTop, width - pad * 2, photoHeight, 32);
  ctx.clip();
  drawCoverImage(ctx, petPhoto, pad, photoTop, width - pad * 2, photoHeight);
  ctx.restore();

  ctx.fillStyle = "#3b3229";
  ctx.font = "600 24px Georgia, serif";
  ctx.textAlign = "left";
  ctx.textBaseline = "alphabetic";
  ctx.fillText("SHELTERBOOST SPONSOR CARD", pad, 92);

  ctx.font = "700 64px Georgia, serif";
  ctx.fillText(String(pet?.name ?? pet?.id ?? "Shelter pet").slice(0, 36), pad, 168);

  const goal = formatGoal(pet, currency) ?? `${currencySymbol(currency)}0 · care`;
  ctx.font = "600 36px Georgia, serif";
  ctx.fillStyle = "#3b3229";
  ctx.fillText(goal, pad, photoTop + photoHeight + 74);

  ctx.font = "400 26px Georgia, serif";
  ctx.fillStyle = "#5f5548";
  const story = pet?.Description ?? pet?.story ?? pet?.carePurpose ?? "";
  wrapText(ctx, story, pad, photoTop + photoHeight + 122, width - pad * 2, 36, 4);

  if (shelterName) {
    ctx.font = "600 24px Georgia, serif";
    ctx.fillStyle = "#3b3229";
    ctx.fillText(String(shelterName).slice(0, 70), pad, photoTop + photoHeight + 292);
  }

  const code = refCode ?? pet?.refCode ?? (pet?.id ? `${pet.id}-SPOT` : "SB-0000-SPOT");
  drawRoundedRect(ctx, pad, photoTop + photoHeight + 330, width - pad * 2, 116, 24);
  ctx.fillStyle = "rgba(59, 50, 41, 0.07)";
  ctx.fill();
  ctx.fillStyle = "#3b3229";
  ctx.font = "600 24px Georgia, serif";
  ctx.fillText("Reference code (copy this with your gift)", pad + 28, photoTop + photoHeight + 372);
  ctx.font = "700 42px Georgia, serif";
  ctx.fillText(code, pad + 28, photoTop + photoHeight + 424);

  drawFooter(ctx, width, height, {
    refCode: code,
    tag: isDemoPet(pet) ? "Demo campaign" : "Sponsor",
    note: isDemoPet(pet) ? "Demo campaign · No payment collected" : "Support is arranged directly with the shelter",
  });

  return { width, height, refCode: code, dataUrl: canvas.toDataURL("image/png") };
}

function computeLuminanceHistogram(data) {
  const histogram = new Uint32Array(256);
  const total = data.length / 4;
  for (let i = 0; i < data.length; i += 4) {
    const luma = Math.round(0.2126 * data[i] + 0.7152 * data[i + 1] + 0.0722 * data[i + 2]);
    histogram[Math.min(255, Math.max(0, luma))] += 1;
  }
  let sum = 0;
  for (let value = 0; value < 256; value += 1) {
    sum += value * histogram[value];
  }
  return { histogram, total, meanLuma: total > 0 ? sum / total / 255 : 0 };
}

/**
 * Deterministic, conservative Canvas auto-enhance: 1-99% histogram contrast
 * stretch, a mild exposure lift capped at 1.25x (or 0.90x for over-bright
 * photos), and a gentle centred 4:5 portrait crop. Colours and markings are
 * never repainted or stylised.
 *
 * @param {HTMLCanvasElement} sourceCanvas
 * @returns {{canvas: HTMLCanvasElement, meanLumaBefore: number, meanLumaAfter: number, contrastStretch: {low: number, high: number}, exposureFactor: number}}
 */
export function applyConservativeAutoEnhance(sourceCanvas) {
  const sourceCtx = validateCanvas(sourceCanvas);
  if (sourceCanvas.width <= 0 || sourceCanvas.height <= 0) {
    throw new RangeError("applyConservativeAutoEnhance requires a non-empty canvas");
  }
  const sourceData = sourceCtx.getImageData(0, 0, sourceCanvas.width, sourceCanvas.height);
  const { histogram, total, meanLuma } = computeLuminanceHistogram(sourceData.data);

  const lowTarget = Math.floor(total * 0.01);
  const highTarget = Math.floor(total * 0.99);
  let cumulative = 0;
  let low = 0;
  let high = 255;
  for (let value = 0; value < 256; value += 1) {
    cumulative += histogram[value];
    if (cumulative > lowTarget) {
      low = value;
      break;
    }
  }
  cumulative = 0;
  for (let value = 0; value < 256; value += 1) {
    cumulative += histogram[value];
    if (cumulative >= highTarget) {
      high = value;
      break;
    }
  }
  if (high <= low) {
    low = 0;
    high = 255;
  }
  const exposureFactor = meanLuma < 0.44 ? 1.25 : meanLuma > 0.85 ? 0.9 : 1;
  const range = high - low;

  const enhanced = sourceData.data;
  for (let i = 0; i < enhanced.length; i += 4) {
    for (let channel = 0; channel < 3; channel += 1) {
      const raw = enhanced[i + channel];
      const stretched = Math.round(((raw - low) / range) * 255);
      const clamped = Math.min(255, Math.max(0, stretched));
      enhanced[i + channel] = Math.min(255, Math.max(0, Math.round(clamped * exposureFactor)));
    }
  }

  const target = typeof document !== "undefined" && document.createElement
    ? document.createElement("canvas")
    : typeof OffscreenCanvas !== "undefined"
      ? new OffscreenCanvas(sourceCanvas.width, sourceCanvas.height)
      : null;
  if (!target) {
    throw new Error("no canvas factory available for auto-enhance output");
  }

  const aspect = 4 / 5;
  const sourceAspect = sourceCanvas.width / sourceCanvas.height;
  let cropWidth = sourceCanvas.width;
  let cropHeight = sourceCanvas.height;
  let cropX = 0;
  let cropY = 0;
  if (sourceAspect > aspect) {
    cropWidth = Math.round(sourceCanvas.height * aspect);
    cropX = Math.round((sourceCanvas.width - cropWidth) / 2);
  } else if (sourceAspect < aspect) {
    cropHeight = Math.round(sourceCanvas.width / aspect);
    cropY = Math.round((sourceCanvas.height - cropHeight) / 2);
  }
  cropWidth = Math.max(1, Math.min(sourceCanvas.width, cropWidth));
  cropHeight = Math.max(1, Math.min(sourceCanvas.height, cropHeight));

  target.width = cropWidth;
  target.height = cropHeight;
  const targetCtx = target.getContext("2d");
  if (!targetCtx) {
    throw new Error("2D canvas context unavailable for auto-enhance output");
  }
  const outputData = targetCtx.createImageData(cropWidth, cropHeight);
  const output = outputData.data;
  for (let y = 0; y < cropHeight; y += 1) {
    const srcRow = ((cropY + y) * sourceCanvas.width + cropX) * 4;
    const dstRow = y * cropWidth * 4;
    output.set(enhanced.subarray(srcRow, srcRow + cropWidth * 4), dstRow);
  }
  targetCtx.putImageData(outputData, 0, 0);
  const after = computeLuminanceHistogram(output);

  return {
    canvas: target,
    meanLumaBefore: Math.round(meanLuma * 10000) / 10000,
    meanLumaAfter: Math.round(after.meanLuma * 10000) / 10000,
    contrastStretch: { low, high },
    exposureFactor,
  };
}

export const KEEPSAKE_TEMPLATE_IDS = Object.freeze(Object.keys(KEEPSAKE_TEMPLATES));
export const KEEPSAKE_LIMITS = Object.freeze({ portrait: { ...KEEPSAKE_FORMATS.portrait }, square: { ...KEEPSAKE_FORMATS.square } });


/** A cancelled share is final. Only unsupported or failed file shares use the fallback. */
export async function shareOrSaveKeepsake(blob, caption, { navigator, download, copy }) {
  const name = "shelterboost-keepsake.png";
  if (!blob) throw new Error("Could not encode the PNG. Try Download PNG.");
  if (typeof File === "function" && typeof navigator.share === "function") {
    try {
      const file = new File([blob], name, { type: "image/png" });
      const payload = { files: [file], title: "ShelterBoost keepsake", text: caption };
      if (navigator.canShare?.(payload)) {
        await navigator.share(payload);
        return "shared";
      }
    } catch (error) {
      if (error?.name === "AbortError") return "cancelled";
    }
  }
  download(name, blob);
  await copy(caption);
  return "downloaded";
}
