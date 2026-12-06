import assert from "node:assert/strict";
import test from "node:test";
import {
  canvasToFrame,
  computeContainRect,
  frameBoxToCanvas,
  frameToCanvas,
} from "./coordinates.ts";

test("letterboxing maps center & corners accurately", () => {
  // 16:9 video (1280x720) inside a square 800x800 canvas -> vertical letterboxing
  const vp = {
    canvasWidth: 800,
    canvasHeight: 800,
    frameWidth: 1280,
    frameHeight: 720,
    zoom: 1,
    panX: 0,
    panY: 0,
  };
  const rect = computeContainRect(800, 800, 1280, 720);
  assert.equal(rect.x, 0);
  assert.equal(rect.width, 800);
  assert.equal(rect.height, 450);
  assert.equal(rect.y, 175);

  // Clicking top-left of letterbox bar (x=0, y=50) should report out-of-bounds
  const oob = canvasToFrame(0, 50, vp);
  assert.equal(oob.inBounds, false);

  // Clicking exact video center (400, 400) -> (640, 360)
  const center = canvasToFrame(400, 400, vp);
  assert.equal(center.inBounds, true);
  assert.ok(Math.abs(center.x - 640) < 0.05);
  assert.ok(Math.abs(center.y - 360) < 0.05);
});

test("canvasToFrame and frameToCanvas are exact inverses under zoom and pan", () => {
  const vp = {
    canvasWidth: 1000,
    canvasHeight: 600,
    frameWidth: 1920,
    frameHeight: 1080,
    zoom: 2.25,
    panX: -85,
    panY: 42,
  };
  const origX = 1324.5;
  const origY = 712.25;
  const c = frameToCanvas(origX, origY, vp);
  const back = canvasToFrame(c.x, c.y, vp);
  assert.equal(back.inBounds, true);
  assert.ok(Math.abs(back.x - origX) < 0.05);
  assert.ok(Math.abs(back.y - origY) < 0.05);

  const cBox = frameBoxToCanvas([100, 200, 500, 600], vp);
  assert.ok(cBox.width > 0 && cBox.height > 0);
});
