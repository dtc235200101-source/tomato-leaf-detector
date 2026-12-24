import type { Detection } from "../api/types";

export interface Rect {
  x: number;
  y: number;
  width: number;
  height: number;
}

function channelLuminance(value: number): number {
  const channel = value / 255;
  return channel <= 0.03928 ? channel / 12.92 : ((channel + 0.055) / 1.055) ** 2.4;
}

/** Pick near-white or near-black label text with the higher contrast against a hex fill. */
export function readableTextColor(background: string): string {
  const match = /^#([0-9a-f]{6})$/i.exec(background.trim());
  if (!match) return "#101613";
  const hex = match[1];
  const [r, g, b] = [0, 2, 4].map((offset) => channelLuminance(Number.parseInt(hex.slice(offset, offset + 2), 16)));
  const luminance = 0.2126 * r + 0.7152 * g + 0.0722 * b;
  const contrastOnWhite = 1.05 / (luminance + 0.05);
  const contrastOnDark = (luminance + 0.05) / 0.05;
  return contrastOnWhite >= contrastOnDark ? "#ffffff" : "#101613";
}

function withAlpha(color: string, alpha: number): string {
  const match = /^#([0-9a-f]{6})$/i.exec(color.trim());
  if (!match) return `rgba(16, 185, 129, ${alpha})`;
  const hex = match[1];
  const [r, g, b] = [0, 2, 4].map((offset) => Number.parseInt(hex.slice(offset, offset + 2), 16));
  return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}

function roundRect(context: CanvasRenderingContext2D, rect: Rect, radius: number): void {
  const r = Math.min(radius, rect.width / 2, rect.height / 2);
  context.beginPath();
  context.moveTo(rect.x + r, rect.y);
  context.lineTo(rect.x + rect.width - r, rect.y);
  context.quadraticCurveTo(rect.x + rect.width, rect.y, rect.x + rect.width, rect.y + r);
  context.lineTo(rect.x + rect.width, rect.y + rect.height - r);
  context.quadraticCurveTo(rect.x + rect.width, rect.y + rect.height, rect.x + rect.width - r, rect.y + rect.height);
  context.lineTo(rect.x + r, rect.y + rect.height);
  context.quadraticCurveTo(rect.x, rect.y + rect.height, rect.x, rect.y + rect.height - r);
  context.lineTo(rect.x, rect.y + r);
  context.quadraticCurveTo(rect.x, rect.y, rect.x + r, rect.y);
  context.closePath();
}

function overlaps(a: Rect, b: Rect): boolean {
  return a.x < b.x + b.width && b.x < a.x + a.width && a.y < b.y + b.height && b.y < a.y + a.height;
}

function fitLabel(context: CanvasRenderingContext2D, text: string, maxWidth: number): string {
  if (context.measureText(text).width <= maxWidth) return text;
  let trimmed = text;
  while (trimmed.length > 1 && context.measureText(`${trimmed}…`).width > maxWidth) {
    trimmed = trimmed.slice(0, -1);
  }
  return `${trimmed.trimEnd()}…`;
}

export function containRect(containerWidth: number, containerHeight: number, imageWidth: number, imageHeight: number): Rect {
  const scale = Math.min(containerWidth / imageWidth, containerHeight / imageHeight);
  const width = imageWidth * scale;
  const height = imageHeight * scale;
  return { x: (containerWidth - width) / 2, y: (containerHeight - height) / 2, width, height };
}

export function mapNormalizedBox(box: Detection["box"], rect: Rect): Rect {
  const [x1, y1, x2, y2] = box;
  return { x: rect.x + x1 * rect.width, y: rect.y + y1 * rect.height, width: (x2 - x1) * rect.width, height: (y2 - y1) * rect.height };
}

export function drawDetections(
  context: CanvasRenderingContext2D,
  container: { width: number; height: number },
  image: { width: number; height: number },
  detections: Detection[],
  colorForClass: (className: string) => string,
  labelForClass?: (className: string) => string,
): void {
  const rect = containRect(container.width, container.height, image.width, image.height);
  context.clearRect(0, 0, container.width, container.height);
  if (detections.length === 0) return;

  const shortSide = Math.min(container.width, container.height);
  const lineWidth = Math.max(2, Math.min(4, shortSide / 220));
  const fontSize = Math.max(11, Math.min(16, shortSide / 40));
  const labelHeight = Math.round(fontSize * 1.7);
  const padX = Math.round(fontSize * 0.6);
  const placedLabels: Rect[] = [];

  for (const detection of detections) {
    const box = mapNormalizedBox(detection.box, rect);
    const color = colorForClass(detection.class_name);

    // Translucent fill + white halo keep the box visible on both light leaves and dark soil.
    context.fillStyle = withAlpha(color, 0.1);
    context.fillRect(box.x, box.y, box.width, box.height);
    context.lineJoin = "round";
    context.strokeStyle = "rgba(255, 255, 255, 0.9)";
    context.lineWidth = lineWidth + 2;
    context.strokeRect(box.x, box.y, box.width, box.height);
    context.strokeStyle = color;
    context.lineWidth = lineWidth;
    context.strokeRect(box.x, box.y, box.width, box.height);

    const name = labelForClass?.(detection.class_name) ?? detection.class_name;
    context.font = `600 ${fontSize}px system-ui, -apple-system, "Segoe UI", sans-serif`;
    const label = fitLabel(context, `${name} · ${(detection.score * 100).toFixed(0)}%`, Math.max(rect.width * 0.5, 90));
    const labelWidth = Math.min(rect.width, context.measureText(label).width + padX * 2);
    const labelX = Math.min(Math.max(box.x, rect.x), rect.x + rect.width - labelWidth);

    // Prefer the strip above the box; fall back to just inside its top edge.
    let labelY = box.y - labelHeight - 4;
    if (labelY < rect.y) labelY = box.y + 4;
    for (let attempt = 0; attempt < 10; attempt += 1) {
      const candidate = { x: labelX, y: labelY, width: labelWidth, height: labelHeight };
      if (!placedLabels.some((other) => overlaps(candidate, other))) break;
      labelY += labelHeight + 3;
    }
    labelY = Math.min(labelY, rect.y + rect.height - labelHeight);
    placedLabels.push({ x: labelX, y: labelY, width: labelWidth, height: labelHeight });

    context.fillStyle = color;
    roundRect(context, { x: labelX, y: labelY, width: labelWidth, height: labelHeight }, 6);
    context.fill();
    context.fillStyle = readableTextColor(color);
    context.textBaseline = "middle";
    context.fillText(label, labelX + padX, labelY + labelHeight / 2 + 0.5);
    context.textBaseline = "alphabetic";
  }
}
