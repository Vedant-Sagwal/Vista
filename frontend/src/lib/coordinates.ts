/**
 * Exact invertible coordinate transformations between browser Canvas space
 * and original video-frame pixel space.
 *
 * Accounts for:
 * - Video aspect-ratio contain scaling & letterboxing offsets
 * - Interactive zoom around the canvas center
 * - Interactive pan translation in canvas CSS pixels
 */

export interface ViewportTransform {
  canvasWidth: number;
  canvasHeight: number;
  frameWidth: number;
  frameHeight: number;
  zoom: number;
  panX: number;
  panY: number;
}

export interface DrawRect {
  x: number;
  y: number;
  width: number;
  height: number;
  scale: number;
}

export function computeContainRect(
  canvasWidth: number,
  canvasHeight: number,
  frameWidth: number,
  frameHeight: number,
): DrawRect {
  if (canvasWidth <= 0 || canvasHeight <= 0 || frameWidth <= 0 || frameHeight <= 0) {
    return { x: 0, y: 0, width: 0, height: 0, scale: 1 };
  }
  const scale = Math.min(canvasWidth / frameWidth, canvasHeight / frameHeight);
  const width = frameWidth * scale;
  const height = frameHeight * scale;
  const x = (canvasWidth - width) / 2;
  const y = (canvasHeight - height) / 2;
  return { x, y, width, height, scale };
}

export function computeZoomedDrawRect(vp: ViewportTransform): DrawRect {
  const base = computeContainRect(
    vp.canvasWidth,
    vp.canvasHeight,
    vp.frameWidth,
    vp.frameHeight,
  );
  const cx = vp.canvasWidth / 2;
  const cy = vp.canvasHeight / 2;
  const width = base.width * vp.zoom;
  const height = base.height * vp.zoom;
  const x = cx + (base.x - cx) * vp.zoom + vp.panX;
  const y = cy + (base.y - cy) * vp.zoom + vp.panY;
  return {
    x,
    y,
    width,
    height,
    scale: base.scale * vp.zoom,
  };
}

export function canvasToFrame(
  canvasX: number,
  canvasY: number,
  vp: ViewportTransform,
): { x: number; y: number; inBounds: boolean } {
  const rect = computeZoomedDrawRect(vp);
  if (rect.scale <= 0 || vp.frameWidth <= 0 || vp.frameHeight <= 0) {
    return { x: 0, y: 0, inBounds: false };
  }
  const rawX = (canvasX - rect.x) / rect.scale;
  const rawY = (canvasY - rect.y) / rect.scale;
  const inBounds =
    rawX >= 0 && rawX <= vp.frameWidth && rawY >= 0 && rawY <= vp.frameHeight;

  const clampedX = Math.max(0, Math.min(vp.frameWidth - 1e-3, rawX));
  const clampedY = Math.max(0, Math.min(vp.frameHeight - 1e-3, rawY));
  return {
    x: Number(clampedX.toFixed(2)),
    y: Number(clampedY.toFixed(2)),
    inBounds,
  };
}

export function frameToCanvas(
  frameX: number,
  frameY: number,
  vp: ViewportTransform,
): { x: number; y: number } {
  const rect = computeZoomedDrawRect(vp);
  return {
    x: rect.x + frameX * rect.scale,
    y: rect.y + frameY * rect.scale,
  };
}

export function frameBoxToCanvas(
  box: [number, number, number, number],
  vp: ViewportTransform,
): { x: number; y: number; width: number; height: number } {
  const tl = frameToCanvas(box[0], box[1], vp);
  const br = frameToCanvas(box[2], box[3], vp);
  return {
    x: tl.x,
    y: tl.y,
    width: Math.max(0, br.x - tl.x),
    height: Math.max(0, br.y - tl.y),
  };
}
