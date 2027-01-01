/**
 * ShelterBoost Zero-Cost — client-side Canvas keepsake cards, shelter sponsor
 * cards, and conservative photo auto-enhance.
 *
 * Pure browser module: every function takes a caller-supplied HTMLCanvasElement.
 * No network calls, no external fonts, no EXIF metadata is ever written (the
 * PNG encoder only sees the rendered pixels the browser drew here).
 */

const FONT_SANS = '"Avenir Next", "Segoe UI", system-ui, -apple-system, Helvetica, Arial, sans-serif';
const FONT_SERIF = 'Georgia, "Times New Roman", serif';
const FONT_MONO = 'ui-monospace, SFMono-Regular, Menlo, Consolas, monospace';

const KEEPSAKE_TEMPLATES = Object.freeze({
  "passing-spotlight": {
    label: "Passing the Spotlight",
    eyebrow: "Passing the spotlight",
    headline: "Sending a little light forward",
    caption: "A keepsake shared to help an overlooked shelter pet get a second look.",
    accent: "#c56a3e",
    accentSoft: "rgba(197, 106, 62, 0.13)",
    bg: "#f6f3ec",
    frameTint: "#ede7dc",
    ink: "#14201b",
    inkSoft: "#45554e",
  },
  "best-friend": {
    label: "Best Friend",
    eyebrow: "Best friend",
    headline: "Always in my corner",
    caption: "Made in honour of a best friend, to help another animal find theirs.",
    accent: "#1d6449",
    accentSoft: "rgba(29, 100, 73, 0.12)",
    bg: "#f3f6f2",
    frameTint: "#e3ece6",
    ink: "#14201b",
    inkSoft: "#42544b",
  },
  "little-things": {
    label: "The Little Things",
    eyebrow: "The little things",
    headline: "The small moments stay",
    caption: "A keepsake for the little moments, paired with a shelter pet still waiting.",
    accent: "#8a5a44",
    accentSoft: "rgba(138, 90, 68, 0.12)",
    bg: "#f7f3ee",
    frameTint: "#ebe3d9",
    ink: "#1f1b18",
    inkSoft: "#564c44",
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

function drawPawMark(ctx, cx, cy, scale, color) {
  ctx.save();
  ctx.translate(cx, cy);
  ctx.scale(scale, scale);
  ctx.fillStyle = color;
  for (const [dx, dy, rx, ry, angle] of [
    [-66, -28, 17, 25, -0.5], [-26, -60, 19, 28, -0.2],
    [26, -60, 19, 28, 0.2], [66, -28, 17, 25, 0.5],
    [0, 14, 40, 43, 0], [-28, 34, 30, 26, 0], [28, 34, 30, 26, 0],
  ]) {
    ctx.beginPath();
    ctx.ellipse(dx, dy, rx, ry, angle, 0, 2 * Math.PI);
    ctx.fill();
  }
  ctx.restore();
}

function drawCoverImage(ctx, image, x, y, width, height, tint = "#e9e3d8") {
  if (!image) {
    ctx.fillStyle = tint;
    ctx.fillRect(x, y, width, height);
    ctx.save();
    drawRoundedRect(ctx, x + 22, y + 22, width - 44, height - 44, 18);
    ctx.setLineDash([10, 10]);
    ctx.lineWidth = 2.5;
    ctx.strokeStyle = "rgba(29, 100, 73, 0.28)";
    ctx.stroke();
    ctx.restore();
    const cx = x + width / 2;
    const cy = y + height / 2 - 26;
    ctx.save();
    ctx.fillStyle = "rgba(29, 100, 73, 0.09)";
    ctx.beginPath();
    ctx.arc(cx, cy - 4, 96, 0, 2 * Math.PI);
    ctx.fill();
    ctx.restore();
    drawPawMark(ctx, cx, cy, 0.85, "#1d6449");
    ctx.fillStyle = "#14201b";
    ctx.font = `700 28px ${FONT_SANS}`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText("Add your pet’s photo", cx, cy + 126);
    ctx.fillStyle = "#485951";
    ctx.font = `500 20px ${FONT_SANS}`;
    ctx.fillText("or click Try Sample Pet", cx, cy + 162);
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

function drawMattedPhoto(ctx, image, x, y, width, height, { badgeText, badgeAccent, tint } = {}) {
  const mat = 10;
  const outerRadius = 26;
  const innerRadius = 18;

  ctx.save();
  ctx.shadowColor = "rgba(20, 32, 27, 0.14)";
  ctx.shadowBlur = 24;
  ctx.shadowOffsetX = 0;
  ctx.shadowOffsetY = 10;
  drawRoundedRect(ctx, x, y, width, height, outerRadius);
  ctx.fillStyle = "#ffffff";
  ctx.fill();
  ctx.restore();

  ctx.save();
  drawRoundedRect(ctx, x, y, width, height, outerRadius);
  ctx.strokeStyle = "rgba(20, 32, 27, 0.08)";
  ctx.lineWidth = 1.5;
  ctx.stroke();
  ctx.restore();

  const innerX = x + mat;
  const innerY = y + mat;
  const innerW = width - mat * 2;
  const innerH = height - mat * 2;

  ctx.save();
  drawRoundedRect(ctx, innerX, innerY, innerW, innerH, innerRadius);
  ctx.clip();
  drawCoverImage(ctx, image, innerX, innerY, innerW, innerH, tint);

  if (badgeText) {
    ctx.font = `700 18px ${FONT_SANS}`;
    const label = badgeText.toUpperCase();
    const dotSpace = badgeAccent ? 18 : 0;
    const textW = ctx.measureText(label).width;
    const pillW = textW + 32 + dotSpace;
    const pillH = 38;
    const pillX = innerX + 16;
    const pillY = innerY + innerH - pillH - 16;
    drawRoundedRect(ctx, pillX, pillY, pillW, pillH, 19);
    ctx.fillStyle = "rgba(20, 32, 27, 0.82)";
    ctx.fill();
    if (badgeAccent) {
      ctx.fillStyle = badgeAccent;
      ctx.beginPath();
      ctx.arc(pillX + 20, pillY + pillH / 2, 5, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.fillStyle = "#f4f7f5";
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.fillText(label, pillX + 16 + dotSpace, pillY + pillH / 2 + 0.5);
  }
  ctx.restore();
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

function measureWrappedLines(ctx, text, maxWidth, maxLines = 4) {
  const words = String(text ?? "").split(/\s+/).filter(Boolean);
  const lines = [];
  let line = "";
  for (const word of words) {
    const candidate = line.length === 0 ? word : `${line} ${word}`;
    if (ctx.measureText(candidate).width > maxWidth && line.length > 0) {
      lines.push(line);
      line = word;
      if (lines.length >= maxLines) {
        return lines;
      }
    } else {
      line = candidate;
    }
  }
  if (line.length > 0 && lines.length < maxLines) {
    lines.push(line);
  }
  return lines;
}

function wrapText(ctx, text, x, y, maxWidth, lineHeight, maxLines = 4) {
  const lines = measureWrappedLines(ctx, text, maxWidth, maxLines);
  lines.forEach((line, index) => {
    ctx.fillText(line, x, y + index * lineHeight, maxWidth);
  });
  return lines.length;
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
  return `${symbol} ${amount} · ${purpose}`;
}

function drawEditorialFrame(ctx, width, height, accent, ink) {
  ctx.fillStyle = accent;
  ctx.fillRect(0, 0, width, 16);

  ctx.save();
  drawRoundedRect(ctx, 24, 34, width - 48, height - 58, 22);
  ctx.strokeStyle = "rgba(20, 32, 27, 0.085)";
  ctx.lineWidth = 1.5;
  ctx.stroke();
  ctx.restore();

  ctx.fillStyle = ink;
  ctx.font = `700 17px ${FONT_SANS}`;
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  const brandW = ctx.measureText("SHELTERBOOST").width;
  drawPawMark(ctx, width - 64 - brandW - 22, 82, 0.14, accent);
  ctx.fillText("SHELTERBOOST", width - 64, 83);
}

function drawFooter(ctx, width, height, { tag, refCode, note, ink = "#14201b", inkSoft = "#4c5c54" }) {
  const pad = 64;
  const dividerY = height - 144;
  ctx.save();
  ctx.strokeStyle = "rgba(20, 32, 27, 0.12)";
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(pad, dividerY);
  ctx.lineTo(width - pad, dividerY);
  ctx.stroke();
  ctx.restore();

  const footerY = height - 96;
  ctx.textBaseline = "middle";

  if (refCode) {
    const refLabel = `Ref ${refCode}`;
    ctx.font = `700 22px ${FONT_MONO}`;
    const refW = ctx.measureText(refLabel).width + 32;
    drawRoundedRect(ctx, pad, footerY - 22, refW, 44, 12);
    ctx.fillStyle = "rgba(20, 32, 27, 0.07)";
    ctx.fill();
    ctx.fillStyle = ink;
    ctx.textAlign = "left";
    ctx.fillText(refLabel, pad + 16, footerY + 1);
  }
  if (tag) {
    ctx.font = `700 19px ${FONT_SANS}`;
    const tagW = ctx.measureText(tag).width + 36;
    drawRoundedRect(ctx, width - pad - tagW, footerY - 22, tagW, 44, 22);
    ctx.fillStyle = "rgba(29, 100, 73, 0.12)";
    ctx.fill();
    ctx.strokeStyle = "rgba(29, 100, 73, 0.35)";
    ctx.lineWidth = 1.5;
    ctx.stroke();
    ctx.fillStyle = "#124230";
    ctx.textAlign = "right";
    ctx.fillText(tag, width - pad - 18, footerY + 1);
  }
  if (note) {
    ctx.fillStyle = inkSoft;
    ctx.font = `500 18px ${FONT_SANS}`;
    ctx.textAlign = "center";
    ctx.fillText(note, width / 2, height - 44);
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
  const isSquare = chosenFormat === "square";
  resizeCanvas(canvas, width, height);

  ctx.fillStyle = theme.bg;
  ctx.fillRect(0, 0, width, height);
  drawEditorialFrame(ctx, width, height, theme.accent, theme.ink);

  const pad = 64;
  ctx.fillStyle = theme.accent;
  ctx.beginPath();
  ctx.arc(pad + 6, 82, 6, 0, Math.PI * 2);
  ctx.fill();

  ctx.font = `700 20px ${FONT_SANS}`;
  ctx.textAlign = "left";
  ctx.textBaseline = "middle";
  ctx.fillText(theme.eyebrow.toUpperCase(), pad + 22, 83);

  ctx.fillStyle = theme.ink;
  ctx.font = `700 ${isSquare ? 46 : 52}px ${FONT_SERIF}`;
  ctx.textBaseline = "alphabetic";
  ctx.fillText(theme.headline, pad, isSquare ? 148 : 156, width - pad * 2);

  const photoTop = isSquare ? 174 : 190;
  const gap = 30;
  const ownerBoxWidth = Math.round((width - pad * 2 - gap) * 0.5);
  const shelterBoxWidth = width - pad * 2 - ownerBoxWidth - gap;
  const photoHeight = isSquare ? 452 : 616;

  drawMattedPhoto(ctx, ownerPhoto, pad, photoTop, ownerBoxWidth, photoHeight, {
    badgeText: ownerPhoto ? "My pet" : null,
    badgeAccent: "#8fd8ab",
    tint: theme.frameTint,
  });

  drawMattedPhoto(ctx, shelterPhoto, pad + ownerBoxWidth + gap, photoTop, shelterBoxWidth, photoHeight, {
    badgeText: "In shelter care",
    badgeAccent: "#f4b183",
    tint: theme.frameTint,
  });

  const infoY = photoTop + photoHeight + (isSquare ? 44 : 54);
  ctx.textAlign = "left";
  ctx.textBaseline = "alphabetic";

  ctx.fillStyle = theme.ink;
  ctx.font = `700 ${isSquare ? 30 : 34}px ${FONT_SERIF}`;
  ctx.fillText(String(ownerName).slice(0, 48), pad, infoY, ownerBoxWidth);

  ctx.fillStyle = theme.accent;
  ctx.fillRect(pad, infoY + 12, 46, 3.5);

  if (ownerMemory) {
    ctx.font = `italic 400 ${isSquare ? 22 : 25}px ${FONT_SERIF}`;
    ctx.fillStyle = theme.inkSoft;
    wrapText(ctx, `“${ownerMemory.trim()}”`, pad, infoY + 46, ownerBoxWidth, isSquare ? 30 : 34, isSquare ? 2 : 3);
  }

  const rightX = pad + ownerBoxWidth + gap;
  if (shelterPet) {
    ctx.font = `700 ${isSquare ? 30 : 34}px ${FONT_SERIF}`;
    ctx.fillStyle = theme.ink;
    ctx.fillText(String(shelterPet.name ?? shelterPet.id ?? "Shelter pet").slice(0, 48), rightX, infoY, shelterBoxWidth);

    const subBits = [];
    if (shelterPet.city) subBits.push(String(shelterPet.city));
    if (Number.isFinite(Number(shelterPet.intakeDays))) subBits.push(`${shelterPet.intakeDays} days in care`);
    let cursorY = infoY + 28;
    if (subBits.length > 0) {
      ctx.font = `600 18px ${FONT_SANS}`;
      ctx.fillStyle = theme.inkSoft;
      ctx.fillText(subBits.join(" · "), rightX, cursorY, shelterBoxWidth);
      cursorY += 16;
    } else {
      cursorY -= 8;
    }

    const goal = formatGoal(shelterPet, currency);
    if (goal) {
      ctx.font = `600 ${isSquare ? 19 : 21}px ${FONT_SANS}`;
      const goalLines = measureWrappedLines(ctx, goal, shelterBoxWidth - 30, 2);
      const boxH = goalLines.length * (isSquare ? 26 : 29) + 22;
      drawRoundedRect(ctx, rightX, cursorY, shelterBoxWidth, boxH, 12);
      ctx.fillStyle = "rgba(29, 100, 73, 0.09)";
      ctx.fill();
      ctx.fillStyle = "#1d6449";
      ctx.fillRect(rightX, cursorY + 8, 4, boxH - 16);
      ctx.fillStyle = "#124230";
      goalLines.forEach((line, i) => {
        ctx.fillText(line, rightX + 16, cursorY + 28 + i * (isSquare ? 26 : 29), shelterBoxWidth - 26);
      });
      cursorY += boxH + 26;
    }
    if (isDemoPet(shelterPet)) {
      ctx.font = `600 18px ${FONT_SANS}`;
      ctx.fillStyle = "#8a4220";
      ctx.fillText("Demo campaign · No payment collected", rightX, cursorY, shelterBoxWidth);
    }
  }

  ctx.font = `italic 400 ${isSquare ? 21 : 23}px ${FONT_SERIF}`;
  ctx.fillStyle = theme.inkSoft;
  ctx.textAlign = "left";
  wrapText(ctx, theme.caption, pad, height - (isSquare ? 174 : 186), width - pad * 2, 30, 2);

  drawFooter(ctx, width, height, {
    refCode: shelterPet?.refCode ?? shelterPet?.id ?? null,
    tag: isDemoPet(shelterPet) ? "Demo campaign" : "Keepsake",
    note: "ShelterBoost Zero-Cost · Made privately on your device",
    ink: theme.ink,
    inkSoft: theme.inkSoft,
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

  ctx.fillStyle = "#f5f6f2";
  ctx.fillRect(0, 0, width, height);
  drawEditorialFrame(ctx, width, height, "#1d6449", "#14201b");

  const pad = 64;
  ctx.fillStyle = "#1d6449";
  ctx.beginPath();
  ctx.arc(pad + 6, 82, 6, 0, Math.PI * 2);
  ctx.fill();

  ctx.font = `700 20px ${FONT_SANS}`;
  ctx.textAlign = "left";
  ctx.textBaseline = "middle";
  ctx.fillText("SHELTERBOOST SPONSOR CARD", pad + 22, 83);

  ctx.fillStyle = "#14201b";
  ctx.font = `700 60px ${FONT_SERIF}`;
  ctx.textBaseline = "alphabetic";
  ctx.fillText(String(pet?.name ?? pet?.id ?? "Shelter pet").slice(0, 36), pad, 162, width - pad * 2);

  const photoTop = 186;
  const photoHeight = 610;
  drawMattedPhoto(ctx, petPhoto, pad, photoTop, width - pad * 2, photoHeight, {
    badgeText: "Waiting for a home",
    badgeAccent: "#f4b183",
    tint: "#e5ece7",
  });

  const goal = formatGoal(pet, currency) ?? `${currencySymbol(currency)} 0 · care`;
  const goalY = photoTop + photoHeight + 46;
  drawRoundedRect(ctx, pad, goalY - 34, width - pad * 2, 60, 14);
  ctx.fillStyle = "rgba(29, 100, 73, 0.11)";
  ctx.fill();
  ctx.fillStyle = "#1d6449";
  ctx.fillRect(pad, goalY - 24, 5, 40);
  ctx.font = `700 28px ${FONT_SANS}`;
  ctx.fillStyle = "#124230";
  ctx.fillText(goal, pad + 20, goalY + 5, width - pad * 2 - 36);

  ctx.font = `400 24px ${FONT_SERIF}`;
  ctx.fillStyle = "#3f4f47";
  const story = pet?.Description ?? pet?.story ?? pet?.carePurpose ?? "";
  wrapText(ctx, story, pad, goalY + 66, width - pad * 2, 34, 3);

  if (shelterName) {
    ctx.font = `600 20px ${FONT_SANS}`;
    ctx.fillStyle = "#4d5e55";
    ctx.fillText(String(shelterName).slice(0, 72), pad, goalY + 196, width - pad * 2);
  }

  const code = refCode ?? pet?.refCode ?? (pet?.id ? `${pet.id}-SPOT` : "SB-0000-SPOT");
  const refBoxY = goalY + 220;
  drawRoundedRect(ctx, pad, refBoxY, width - pad * 2, 118, 18);
  ctx.fillStyle = "#14201b";
  ctx.fill();
  ctx.fillStyle = "#9fd8bd";
  ctx.font = `700 18px ${FONT_SANS}`;
  ctx.fillText("DUITNOW / BANK TRANSFER REFERENCE (COPY WITH YOUR GIFT)", pad + 28, refBoxY + 40);
  ctx.fillStyle = "#f4f7f5";
  ctx.font = `700 42px ${FONT_MONO}`;
  ctx.fillText(code, pad + 28, refBoxY + 94);

  drawFooter(ctx, width, height, {
    refCode: code,
    tag: isDemoPet(pet) ? "Demo campaign" : "Sponsor",
    note: isDemoPet(pet) ? "Demo campaign · No payment collected" : "Support is arranged directly with the shelter",
    ink: "#14201b",
    inkSoft: "#4d5e55",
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
