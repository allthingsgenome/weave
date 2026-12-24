/**
 * High-DPI 2D animated Weave emblem (dark mode only):
 * - Crisp flat-vector recreation of the official Weave hexagonal knot (assets/icon.png)
 *   on the exact d = 23 5x5 45-degree weave lattice.
 * - Continuously wraps (stitches) and unwraps (unstitches) with uniform dark borders,
 *   seamless buried endpoints, and clean 2D over-under weave crossings.
 * - Stops requestAnimationFrame cleanly on reduced-motion, hidden view, or hidden tab.
 */

const CYCLE_SEC = 18.0;
const INITIAL_PHASE = 0.28;
const RIBBON_WIDTH = 7.0;
const BORDER_PAD = 2.6;
const BORDER_COLOR = "#03060C";

function clamp01(v) {
  return Math.max(0, Math.min(1, v));
}

function easeInOutCubic(t) {
  const x = clamp01(t);
  return x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2;
}

/**
 * Build a smooth arc-length-parameterized polyline from control vertices
 * with quadratic rounded corners (radius 0 preserves crisp geometric miters).
 */
function buildRoundedPath(vertices, cornerRadii, closed = true, stepsPerCorner = 24) {
  const n = vertices.length;
  const raw = [];
  for (let i = 0; i < n; i += 1) {
    const curr = vertices[i];
    if (!closed && (i === 0 || i === n - 1)) {
      raw.push({ x: curr.x, y: curr.y });
      continue;
    }
    const prev = vertices[(i - 1 + n) % n];
    const next = vertices[(i + 1) % n];
    const r = Array.isArray(cornerRadii) ? (cornerRadii[i] || 0) : (cornerRadii || 0);
    const v1x = prev.x - curr.x;
    const v1y = prev.y - curr.y;
    const d1 = Math.hypot(v1x, v1y) || 1;
    const v2x = next.x - curr.x;
    const v2y = next.y - curr.y;
    const d2 = Math.hypot(v2x, v2y) || 1;
    const effR = Math.min(r, Math.min(d1, d2) * 0.48);

    if (effR <= 0.1) {
      raw.push({ x: curr.x, y: curr.y });
      continue;
    }

    const pIn = { x: curr.x + (v1x / d1) * effR, y: curr.y + (v1y / d1) * effR };
    const pOut = { x: curr.x + (v2x / d2) * effR, y: curr.y + (v2y / d2) * effR };
    for (let k = 0; k <= stepsPerCorner; k += 1) {
      const t = k / stepsPerCorner;
      const omt = 1 - t;
      raw.push({
        x: omt * omt * pIn.x + 2 * omt * t * curr.x + t * t * pOut.x,
        y: omt * omt * pIn.y + 2 * omt * t * curr.y + t * t * pOut.y,
      });
    }
  }

  const dense = [];
  const segCount = closed ? raw.length : raw.length - 1;
  for (let i = 0; i < segCount; i += 1) {
    const a = raw[i];
    const b = raw[(i + 1) % raw.length];
    const dist = Math.hypot(b.x - a.x, b.y - a.y);
    const sub = Math.max(1, Math.ceil(dist / 0.9));
    for (let k = 0; k < sub; k += 1) {
      const t = k / sub;
      dense.push({ x: a.x + (b.x - a.x) * t, y: a.y + (b.y - a.y) * t });
    }
  }
  dense.push(
    closed
      ? { x: raw[0].x, y: raw[0].y }
      : { x: raw[raw.length - 1].x, y: raw[raw.length - 1].y }
  );

  let s = 0;
  const pts = [{ x: dense[0].x, y: dense[0].y, s: 0 }];
  for (let i = 1; i < dense.length; i += 1) {
    const step = Math.hypot(dense[i].x - dense[i - 1].x, dense[i].y - dense[i - 1].y);
    if (step < 1e-4) continue;
    s += step;
    pts.push({ x: dense[i].x, y: dense[i].y, s });
  }
  return { pts, totalLen: s, closed };
}

function segmentIntersection(a1, a2, b1, b2) {
  const dax = a2.x - a1.x;
  const day = a2.y - a1.y;
  const dbx = b2.x - b1.x;
  const dby = b2.y - b1.y;
  const denom = dax * dby - day * dbx;
  if (Math.abs(denom) < 1e-5) return null;
  const qpx = b1.x - a1.x;
  const qpy = b1.y - a1.y;
  const t = (qpx * dby - qpy * dbx) / denom;
  const u = (qpx * day - qpy * dax) / denom;
  if (t >= -1e-4 && t <= 1 + 1e-4 && u >= -1e-4 && u <= 1 + 1e-4) {
    const tc = clamp01(t);
    const uc = clamp01(u);
    return {
      x: a1.x + tc * dax,
      y: a1.y + tc * day,
      sA: a1.s + tc * (a2.s - a1.s),
      sB: b1.s + uc * (b2.s - b1.s),
    };
  }
  return null;
}

function rotateClosedPath(built, targetX, targetY) {
  const src = built.pts;
  if (!built.closed || src.length < 4) return built;
  const ring = src.slice(0, -1);
  let bestIdx = 0;
  let bestDist = Infinity;
  for (let i = 0; i < ring.length; i += 1) {
    const d = Math.hypot(ring[i].x - targetX, ring[i].y - targetY);
    if (d < bestDist) {
      bestDist = d;
      bestIdx = i;
    }
  }
  const rotated = [];
  for (let k = 0; k < ring.length; k += 1) {
    rotated.push(ring[(bestIdx + k) % ring.length]);
  }
  rotated.push({ x: rotated[0].x, y: rotated[0].y });

  let s = 0;
  const pts = [{ x: rotated[0].x, y: rotated[0].y, s: 0 }];
  for (let i = 1; i < rotated.length; i += 1) {
    const step = Math.hypot(rotated[i].x - rotated[i - 1].x, rotated[i].y - rotated[i - 1].y);
    if (step < 1e-4) continue;
    s += step;
    pts.push({ x: rotated[i].x, y: rotated[i].y, s });
  }
  return { pts, totalLen: s, closed: true };
}

/**
 * Exact 2D flat vector geometry matching assets/icon.png on the d = 23 5x5 45-degree
 * lattice inside the pointy-top hexagon (0, +-69), (+-57.5, +-34.5).
 *
 * Strict topological layer order (bottom -> top) guarantees zero exposed seams at all 6 corners.
 */
export function buildExactWeaveIcon() {
  const paths = [
    // 0: Medium Teal SW upper inner diagonal (buried under outer-se-top -> buried under navy-left #5)
    {
      id: "teal-sw-upper",
      role: "teal-mid",
      width: RIBBON_WIDTH,
      staggerIn: 0.045,
      staggerOut: 0.0,
      ...buildRoundedPath(
        [
          { x: 12.5, y: -35.5 },
          { x: -57.5, y: 34.5 },
        ],
        [0, 0],
        false
      ),
    },
    // 1: Medium Teal SW lower inner diagonal (buried under outer-se-bot -> buried under navy-right #2)
    {
      id: "teal-sw-lower",
      role: "teal-mid",
      width: RIBBON_WIDTH,
      staggerIn: 0.045,
      staggerOut: 0.0,
      ...buildRoundedPath(
        [
          { x: -12.5, y: 35.5 },
          { x: 57.5, y: -34.5 },
        ],
        [0, 0],
        false
      ),
    },
    // 2: Outer Medium Teal SE upper leg (buried under figure8 -> buried under teal-sash #3)
    {
      id: "outer-se-top",
      role: "teal-mid",
      width: RIBBON_WIDTH,
      staggerIn: 0.055,
      staggerOut: 0.01,
      ...buildRoundedPath(
        [
          { x: -14.375, y: -60.375 },
          { x: 57.5, y: 11.5 },
          { x: 57.5, y: 34.5 },
        ],
        [0, 12.5, 0],
        false
      ),
    },
    // 3: Outer Medium Teal SE lower leg (buried under figure8 -> buried under teal-sash #6)
    {
      id: "outer-se-bot",
      role: "teal-mid",
      width: RIBBON_WIDTH,
      staggerIn: 0.055,
      staggerOut: 0.01,
      ...buildRoundedPath(
        [
          { x: 14.375, y: 60.375 },
          { x: -57.5, y: -11.5 },
          { x: -57.5, y: -34.5 },
        ],
        [0, 12.5, 0],
        false
      ),
    },
    // 4: Solid Dark Navy Left-to-Bottom-Left continuous corner (#5) + LL shoulder
    {
      id: "navy-left",
      role: "navy",
      width: RIBBON_WIDTH,
      staggerIn: 0.02,
      staggerOut: 0.03,
      ...buildRoundedPath(
        [
          { x: 14.375, y: -60.375 },
          { x: -57.5, y: 11.5 },
          { x: -57.5, y: 34.5 },
          { x: -38.0, y: 46.2 },
          { x: -23.0, y: 46.0 },
          { x: -10.5, y: 33.5 },
        ],
        [0, 12.5, 0, 13, 10, 0],
        false
      ),
    },
    // 5: Solid Dark Navy Right-to-Top-Right continuous corner (#2) + UR shoulder
    {
      id: "navy-right",
      role: "navy",
      width: RIBBON_WIDTH,
      staggerIn: 0.02,
      staggerOut: 0.03,
      ...buildRoundedPath(
        [
          { x: -14.375, y: 60.375 },
          { x: 57.5, y: -11.5 },
          { x: 57.5, y: -34.5 },
          { x: 38.0, y: -46.2 },
          { x: 23.0, y: -46.0 },
          { x: 10.5, y: -33.5 },
        ],
        [0, 12.5, 0, 13, 10, 0],
        false
      ),
    },
    // 6: Continuous Closed Figure-8 (amber X center + deep-teal arches + dark-navy peaks #1 & #4)
    {
      id: "figure8",
      role: "figure8",
      width: RIBBON_WIDTH,
      staggerIn: 0.0,
      staggerOut: 0.055,
      ...rotateClosedPath(
        buildRoundedPath(
          [
            { x: -37.0, y: -46.8 },
            { x: 0, y: -69.0 },
            { x: 37.0, y: -46.8 },
            { x: 35.5, y: -35.5 },
            { x: -35.5, y: 35.5 },
            { x: -37.0, y: 46.8 },
            { x: 0, y: 69.0 },
            { x: 37.0, y: 46.8 },
            { x: 35.5, y: 35.5 },
            { x: -35.5, y: -35.5 },
          ],
          [13, 0, 13, 10, 10, 13, 0, 13, 10, 10],
          true
        ),
        -36.2,
        -42.0
      ),
    },
    // 7: Continuous Closed Luminous Teal Main Sash (unbroken sharp corners #6 & #3)
    {
      id: "teal-sash",
      role: "teal-bright",
      width: RIBBON_WIDTH,
      staggerIn: 0.03,
      staggerOut: 0.04,
      ...rotateClosedPath(
        buildRoundedPath(
          [
            { x: -57.5, y: -34.5 },
            { x: -38.0, y: -46.2 },
            { x: -23.0, y: -46.0 },
            { x: 57.5, y: 34.5 },
            { x: 38.0, y: 46.2 },
            { x: 23.0, y: 46.0 },
          ],
          [1.8, 13, 10, 1.8, 13, 10],
          true
        ),
        -30.5,
        -46.1
      ),
    },
  ];

  // Shared outer hexagon corner/rim junctions where strands tuck cleanly rather than cross
  const cornerJunctions = [
    { x: 0, y: -69.0 },
    { x: 0, y: 69.0 },
    { x: -57.5, y: -34.5 },
    { x: 57.5, y: 34.5 },
    { x: 57.5, y: -34.5 },
    { x: -57.5, y: 34.5 },
    { x: -14.375, y: -60.375 },
    { x: 14.375, y: -60.375 },
    { x: -14.375, y: 60.375 },
    { x: 14.375, y: 60.375 },
  ];

  const crossings = [];
  for (let ri = 0; ri < paths.length; ri += 1) {
    for (let rj = ri; rj < paths.length; rj += 1) {
      const pA = paths[ri].pts;
      const pB = paths[rj].pts;
      const lenA = paths[ri].totalLen;
      for (let i = 0; i < pA.length - 1; i += 1) {
        const jStart = ri === rj ? i + 2 : 0;
        for (let j = jStart; j < pB.length - 1; j += 1) {
          if (ri === rj) {
            const ds = Math.abs(pA[i].s - pA[j].s);
            if (ds < 22 || lenA - ds < 22) continue;
          }
          const hit = segmentIntersection(pA[i], pA[i + 1], pB[j], pB[j + 1]);
          if (!hit) continue;
          if (cornerJunctions.some((jn) => Math.hypot(jn.x - hit.x, jn.y - hit.y) < 10.5)) {
            continue;
          }
          if (
            crossings.some(
              (c) => c.ri === ri && c.rj === rj && Math.hypot(c.x - hit.x, c.y - hit.y) < 5.5
            )
          ) {
            continue;
          }

          const isShoulderOverFig8 =
            (paths[ri].id === "figure8" || paths[rj].id === "figure8") &&
            Math.abs(hit.x) > 26 &&
            Math.abs(hit.y) > 36;

          let overIsA;
          if (isShoulderOverFig8) {
            overIsA = paths[ri].id !== "figure8";
          } else {
            const uIdx = Math.round((hit.y + hit.x) / 23);
            const vIdx = Math.round((hit.y - hit.x) / 23);
            const dirA = (pA[i + 1].x - pA[i].x) * (pA[i + 1].y - pA[i].y);
            const aIsNWSE = dirA > 0;
            let nwseOver = Math.abs(uIdx + vIdx) % 2 === 1;
            if (Math.abs(vIdx) === 2) {
              if (uIdx === 0 || (Math.abs(uIdx) === 2 && uIdx * vIdx < 0)) {
                nwseOver = true;
              } else if (Math.abs(uIdx) === 1 && uIdx * vIdx < 0) {
                nwseOver = false;
              }
            }
            overIsA = aIsNWSE ? nwseOver : !nwseOver;
          }

          crossings.push({
            ri,
            rj,
            sA: hit.sA,
            sB: hit.sB,
            x: hit.x,
            y: hit.y,
            overIsA,
            isShoulder: isShoulderOverFig8,
          });
        }
      }
    }
  }

  // Draw wide shallow shoulder bridges before interior lattice bridges so adjacent lattice crossings stay crisp
  crossings.sort((a, b) => Number(Boolean(b.isShoulder)) - Number(Boolean(a.isShoulder)));
  return { paths, crossings };
}

function samplePointAtS(path, s) {
  const pts = path.pts;
  const clamped = Math.max(0, Math.min(path.totalLen, s));
  let lo = 0;
  let hi = pts.length - 1;
  while (lo + 1 < hi) {
    const mid = (lo + hi) >> 1;
    if (pts[mid].s <= clamped) lo = mid;
    else hi = mid;
  }
  const a = pts[lo];
  const b = pts[hi];
  const span = b.s - a.s;
  const t = span > 1e-5 ? (clamped - a.s) / span : 0;
  return {
    x: a.x + (b.x - a.x) * t,
    y: a.y + (b.y - a.y) * t,
  };
}

function sliceSubpath(path, sStart, sEnd) {
  const s0 = Math.max(0, Math.min(path.totalLen, sStart));
  const s1 = Math.max(0, Math.min(path.totalLen, sEnd));
  if (s1 - s0 < 0.25) return [];
  const out = [samplePointAtS(path, s0)];
  const pts = path.pts;
  for (let i = 0; i < pts.length; i += 1) {
    if (pts[i].s > s0 && pts[i].s < s1) {
      out.push(pts[i]);
    }
  }
  out.push(samplePointAtS(path, s1));
  return out;
}

function colorForRole(role, pt) {
  if (role === "figure8") {
    if (Math.abs(pt.y) <= 44.0) return "#E99F2D";
    if (Math.abs(pt.x) <= 14.375) return "#2B485E";
    return "#158686";
  }
  if (role === "navy") return "#2B485E";
  if (role === "teal-mid") return "#189796";
  return "#2AD2CB";
}

function baseColorForRole(role) {
  if (role === "figure8") return "#E99F2D";
  return colorForRole(role, { x: 0, y: 0 });
}

function computePathWindow(cycleFrac, path, reduced) {
  if (reduced) {
    return { tail: 0, head: 1, mode: "locked" };
  }
  // 0.00..0.22: Fluid wrap / stitch in (~3.96s)
  // 0.22..0.64: Generous fully woven locked hold (~7.56s)
  // 0.64..0.84: Fluid unwrap / unstitch out (~3.60s)
  // 0.84..1.00: Calm unwrapped CAD guide pause (~2.88s)
  if (cycleFrac < 0.22) {
    const start = path.staggerIn;
    const span = 0.155;
    const local = easeInOutCubic((cycleFrac - start) / span);
    return {
      tail: 0,
      head: local,
      mode: local > 0 && local < 1 ? "stitching" : "locked",
    };
  }
  if (cycleFrac < 0.64) {
    return { tail: 0, head: 1, mode: "locked" };
  }
  if (cycleFrac < 0.84) {
    const start = 0.64 + path.staggerOut;
    const span = 0.14;
    const local = easeInOutCubic((cycleFrac - start) / span);
    return {
      tail: local,
      head: 1,
      mode: local > 0 && local < 1 ? "unstitching" : "empty",
    };
  }
  return { tail: 1, head: 1, mode: "empty" };
}

function findNearestS(path, targetX, targetY) {
  let bestS = 0;
  let bestDist = Infinity;
  for (let i = 0; i < path.pts.length; i += 1) {
    const pt = path.pts[i];
    const d = Math.hypot(pt.x - targetX, pt.y - targetY);
    if (d < bestDist) {
      bestDist = d;
      bestS = pt.s;
    }
  }
  return bestS;
}

function renderWeaveEmblem(ctx, icon, { cx, cy, iconScale, windows }) {
  const strokePts = (pts, closeLoop = false) => {
    const count = closeLoop ? pts.length - 1 : pts.length;
    if (count < 2) return;
    ctx.beginPath();
    ctx.moveTo(cx + pts[0].x * iconScale, cy + pts[0].y * iconScale);
    for (let i = 1; i < count; i += 1) {
      ctx.lineTo(cx + pts[i].x * iconScale, cy + pts[i].y * iconScale);
    }
    if (closeLoop) ctx.closePath();
    ctx.stroke();
  };

  const sliceBridge = (path, s0, s1, allowWrap) => {
    if (!allowWrap || !path.closed) {
      return sliceSubpath(path, s0, s1);
    }
    const len = path.totalLen;
    if (s0 >= 0 && s1 <= len) {
      return sliceSubpath(path, s0, s1);
    }
    if (s0 < 0) {
      const tail = sliceSubpath(path, len + s0, len);
      const head = sliceSubpath(path, 0, s1);
      return tail.concat(head.slice(1));
    }
    const tail = sliceSubpath(path, s0, len);
    const head = sliceSubpath(path, 0, s1 - len);
    return tail.concat(head.slice(1));
  };

  const drawTipCircle = (pt, radius, fillStyle) => {
    ctx.fillStyle = fillStyle;
    ctx.beginPath();
    ctx.arc(cx + pt.x * iconScale, cy + pt.y * iconScale, radius, 0, Math.PI * 2);
    ctx.fill();
  };

  const strokeColoredFill = (path, pts, widthPx, closeLoop, roundStart, roundEnd) => {
    if (pts.length < 2) return;
    ctx.lineJoin = "miter";
    ctx.miterLimit = 3.0;
    ctx.lineWidth = widthPx;
    ctx.lineCap = "butt";

    const baseCol = baseColorForRole(path.role);
    ctx.strokeStyle = baseCol;
    strokePts(pts, closeLoop);

    if (path.role === "figure8") {
      const endIdx = closeLoop ? pts.length - 1 : pts.length;
      let i = 0;
      while (i < endIdx) {
        const col = colorForRole(path.role, pts[i]);
        if (col === baseCol) {
          i += 1;
          continue;
        }
        const runStart = i;
        while (i < endIdx && colorForRole(path.role, pts[i]) === col) {
          i += 1;
        }
        const segStart = Math.max(0, runStart - 1);
        const segEnd = Math.min(pts.length, i + 1);
        const segPts = pts.slice(segStart, segEnd);
        if (segPts.length >= 2) {
          ctx.lineJoin = "miter";
          ctx.miterLimit = 3.0;
          ctx.lineCap = "butt";
          ctx.lineWidth = widthPx;
          ctx.strokeStyle = col;
          strokePts(segPts, false);
        }
      }
    }

    if (!closeLoop) {
      const r = widthPx * 0.5;
      if (roundStart) {
        drawTipCircle(pts[0], r, colorForRole(path.role, pts[0]));
      }
      if (roundEnd) {
        const last = pts[pts.length - 1];
        drawTipCircle(last, r, colorForRole(path.role, last));
      }
    }
  };

  const strokeBorderedRibbon = (path, pts, closeLoop, roundStart, roundEnd) => {
    if (pts.length < 2) return;
    const borderW = (path.width + BORDER_PAD) * iconScale;
    ctx.lineJoin = "miter";
    ctx.miterLimit = 3.0;
    ctx.lineCap = "butt";
    ctx.lineWidth = borderW;
    ctx.strokeStyle = BORDER_COLOR;
    strokePts(pts, closeLoop);
    if (!closeLoop) {
      if (roundStart) drawTipCircle(pts[0], borderW * 0.5, BORDER_COLOR);
      if (roundEnd) drawTipCircle(pts[pts.length - 1], borderW * 0.5, BORDER_COLOR);
    }

    strokeColoredFill(path, pts, path.width * iconScale, closeLoop, roundStart, roundEnd);
  };

  // Clip strictly to the exact outer bordered hexagon perimeter so all 6 vertices stay razor-sharp
  ctx.save();
  ctx.beginPath();
  const hex = [
    [0, -74.6],
    [62.3, -37.22],
    [62.3, 37.22],
    [0, 74.6],
    [-62.3, 37.22],
    [-62.3, -37.22],
  ];
  ctx.moveTo(cx + hex[0][0] * iconScale, cy + hex[0][1] * iconScale);
  for (let i = 1; i < hex.length; i += 1) {
    ctx.lineTo(cx + hex[i][0] * iconScale, cy + hex[i][1] * iconScale);
  }
  ctx.closePath();
  ctx.clip();

  // 1. Subtle 2D CAD blueprint guide tracks beneath the weaving strands
  ctx.save();
  ctx.setLineDash([Math.max(2.5, 2.2 * iconScale), Math.max(3.5, 3.0 * iconScale)]);
  ctx.strokeStyle = "rgba(42, 210, 203, 0.22)";
  ctx.lineWidth = Math.max(1.0, 0.72 * iconScale);
  for (const p of icon.paths) {
    strokePts(p.pts, p.closed);
  }
  ctx.restore();

  // 2. Pass 1: Every active ribbon with uniform crisp dark borders and colored core
  for (const w of windows) {
    if (w.wrapped) {
      const tail = sliceSubpath(w.p, w.s0, w.p.totalLen);
      const head = sliceSubpath(w.p, 0, w.s1);
      const pts = tail.concat(head.slice(1));
      strokeBorderedRibbon(w.p, pts, false, false, false);
      continue;
    }
    if (w.s1 - w.s0 < 0.4) continue;
    if (w.p.closed && w.isFull) {
      strokeBorderedRibbon(w.p, w.p.pts, true, false, false);
    } else {
      const pts = sliceSubpath(w.p, w.s0, w.s1);
      const roundStart = w.noCaps ? false : (w.p.closed ? true : w.s0 > 0.5);
      const roundEnd = w.noCaps ? false : (w.p.closed ? true : w.s1 < w.p.totalLen - 0.5);
      strokeBorderedRibbon(w.p, pts, false, roundStart, roundEnd);
    }
  }

  const sInWindow = (s, w) => {
    if (w.wrapped) {
      return s >= w.s0 - 0.5 || s <= w.s1 + 0.5;
    }
    return s >= w.s0 + 0.5 && s <= w.s1 - 0.5;
  };

  // 3. Pass 2: Seamless 2D over-under weave bridges matching Pass 1 border thickness identically
  for (const c of icon.crossings) {
    const overIdx = c.overIsA ? c.ri : c.rj;
    const underIdx = c.overIsA ? c.rj : c.ri;
    if (overIdx > underIdx) continue;

    const wA = windows[c.ri];
    const wB = windows[c.rj];
    if (!sInWindow(c.sA, wA) || !sInWindow(c.sB, wB)) continue;

    const overW = windows[overIdx];
    const overS = c.overIsA ? c.sA : c.sB;
    const allowWrap = overW.p.closed && (overW.isFull || overW.wrapped);
    const bridgeBorderHalf = c.isShoulder ? 12.0 : 7.2;
    const bridgeFillHalf = c.isShoulder ? 13.4 : 8.6;

    const b0 = allowWrap ? overS - bridgeBorderHalf : Math.max(overW.s0, overS - bridgeBorderHalf);
    const b1 = allowWrap ? overS + bridgeBorderHalf : Math.min(overW.s1, overS + bridgeBorderHalf);
    const borderPts = sliceBridge(overW.p, b0, b1, allowWrap);
    if (borderPts.length < 2) continue;

    const f0 = allowWrap ? overS - bridgeFillHalf : Math.max(overW.s0, overS - bridgeFillHalf);
    const f1 = allowWrap ? overS + bridgeFillHalf : Math.min(overW.s1, overS + bridgeFillHalf);
    const fillPts = sliceBridge(overW.p, f0, f1, allowWrap);
    if (fillPts.length < 2) continue;

    ctx.lineJoin = "miter";
    ctx.miterLimit = 3.0;
    ctx.lineCap = "butt";
    ctx.strokeStyle = BORDER_COLOR;
    ctx.lineWidth = (overW.p.width + BORDER_PAD) * iconScale;
    strokePts(borderPts, false);

    strokeColoredFill(overW.p, fillPts, overW.p.width * iconScale, false, false, false);
  }

  ctx.restore();
}

/**
 * Draw a crisp static (non-animated) Weave emblem whose upper-right (`teal-sw-lower`)
 * and lower-right (`outer-se-top`) medium-teal strands unwind cleanly out of the right
 * flank (revealing subtle dashed blueprint tracks) and return both exit anchors +
 * tangent vectors in canvas CSS pixels for the Top-Right Training and Bottom-Right
 * Evaluation Trajectory plots.
 */
export function drawUnwindingWeaveEmblem(
  ctx,
  icon,
  { cx, cy, iconScale, unwindTop = true, unwindBottom = true, unwindTopLeft = false }
) {
  const topPath = icon.paths.find((p) => p.id === "teal-sw-lower");
  const sExitTop = topPath ? findNearestS(topPath, 39.5, -16.5) : 0;

  const botPath = icon.paths.find((p) => p.id === "outer-se-top");
  const sExitBot = botPath ? findNearestS(botPath, 52.0, 6.0) : 0;

  const topLeftPath = icon.paths.find((p) => p.id === "outer-se-bot");
  const sExitTopLeft = topLeftPath ? findNearestS(topLeftPath, -52.0, -6.0) : 0;

  const windows = icon.paths.map((p) => {
    if (unwindTop && p.id === "teal-sw-lower") {
      return {
        p,
        s0: 0,
        s1: sExitTop,
        isFull: false,
        wrapped: false,
        noCaps: true,
        mode: "unwound",
      };
    }
    if (unwindBottom && p.id === "outer-se-top") {
      return {
        p,
        s0: 0,
        s1: sExitBot,
        isFull: false,
        wrapped: false,
        noCaps: true,
        mode: "unwound",
      };
    }
    if (unwindTopLeft && p.id === "outer-se-bot") {
      return {
        p,
        s0: 0,
        s1: sExitTopLeft,
        isFull: false,
        wrapped: false,
        noCaps: true,
        mode: "unwound",
      };
    }
    return {
      p,
      s0: 0,
      s1: p.totalLen,
      isFull: true,
      wrapped: false,
      noCaps: true,
      mode: "locked",
    };
  });

  renderWeaveEmblem(ctx, icon, { cx, cy, iconScale, windows });

  function makeExit(path, sExit) {
    const pPrev = samplePointAtS(path, Math.max(0, sExit - 2.0));
    const pExit = samplePointAtS(path, sExit);
    const dx = pExit.x - pPrev.x;
    const dy = pExit.y - pPrev.y;
    const mag = Math.hypot(dx, dy) || 1;
    return {
      exitX: cx + pExit.x * iconScale,
      exitY: cy + pExit.y * iconScale,
      dirX: dx / mag,
      dirY: dy / mag,
      ribbonWidthPx: path.width * iconScale,
      borderPadPx: BORDER_PAD * iconScale,
      startColor: "#189796",
      color: "#2AD2CB",
      borderColor: BORDER_COLOR,
    };
  }

  const topExit = makeExit(topPath, sExitTop);
  const bottomExit = makeExit(botPath, sExitBot);
  const topLeftExit = makeExit(topLeftPath, sExitTopLeft);

  return {
    ...topExit,
    top: topExit,
    bottom: bottomExit,
    topLeft: topLeftExit,
  };
}

function easeOutCubic(t) {
  const x = Math.max(0, Math.min(1, t));
  return 1 - Math.pow(1 - x, 3);
}

function evalCubicBezier(p0, p1, p2, p3, t) {
  const u = 1 - t;
  const tt = t * t;
  const uu = u * u;
  const uuu = uu * u;
  const ttt = tt * t;
  return {
    x: uuu * p0.x + 3 * uu * t * p1.x + 3 * u * tt * p2.x + ttt * p3.x,
    y: uuu * p0.y + 3 * uu * t * p1.y + 3 * u * tt * p2.y + ttt * p3.y,
  };
}

function evalCubicBezierDeriv(p0, p1, p2, p3, t) {
  const u = 1 - t;
  return {
    x: 3 * u * u * (p1.x - p0.x) + 6 * u * t * (p2.x - p1.x) + 3 * t * t * (p3.x - p2.x),
    y: 3 * u * u * (p1.y - p0.y) + 6 * u * t * (p2.y - p1.y) + 3 * t * t * (p3.y - p2.y),
  };
}

/**
 * Draw a smooth tapered ribbon along a cubic Bezier curve from an emblem exit strand
 * into a plot curve or CAD node port.
 */
export function drawTaperedRibbon(ctx, p0, p1, p2, p3, opts) {
  const steps = 104;
  const samples = [];
  for (let i = 0; i <= steps; i += 1) {
    const t = i / steps;
    const pt = evalCubicBezier(p0, p1, p2, p3, t);
    const d = evalCubicBezierDeriv(p0, p1, p2, p3, t);
    const mag = Math.hypot(d.x, d.y) || 1;
    samples.push({
      x: pt.x,
      y: pt.y,
      nx: -d.y / mag,
      ny: d.x / mag,
      t,
    });
  }

  function fillTaperedBand(startHalfW, endHalfW, fillStyle) {
    ctx.save();
    ctx.fillStyle = fillStyle;
    ctx.beginPath();
    for (let i = 0; i < samples.length; i += 1) {
      const s = samples[i];
      const k = easeOutCubic(Math.min(1, s.t / 0.72));
      const hw = startHalfW + (endHalfW - startHalfW) * k;
      const lx = s.x + s.nx * hw;
      const ly = s.y + s.ny * hw;
      if (i === 0) ctx.moveTo(lx, ly);
      else ctx.lineTo(lx, ly);
    }
    for (let i = samples.length - 1; i >= 0; i -= 1) {
      const s = samples[i];
      const k = easeOutCubic(Math.min(1, s.t / 0.72));
      const hw = startHalfW + (endHalfW - startHalfW) * k;
      const rx = s.x - s.nx * hw;
      const ry = s.y - s.ny * hw;
      ctx.lineTo(rx, ry);
    }
    ctx.closePath();
    ctx.fill();
    ctx.restore();
  }

  const startCoreHW = opts.startWidth * 0.5;
  const startBorderHW = (opts.startWidth + opts.borderPad) * 0.5;
  const endCoreHW = opts.endWidth * 0.5;

  const coreGrad = ctx.createLinearGradient(p0.x, p0.y, p3.x, p3.y);
  coreGrad.addColorStop(0, opts.startColor || opts.color);
  coreGrad.addColorStop(0.45, opts.midColor || opts.color);
  coreGrad.addColorStop(1, opts.endColor || opts.color);

  fillTaperedBand(startCoreHW + 2.8, endCoreHW + 3.8, opts.glowColor || "rgba(42, 210, 203, 0.13)");
  fillTaperedBand(startBorderHW, endCoreHW + 0.4, opts.borderColor);
  fillTaperedBand(startCoreHW, endCoreHW, coreGrad);
}

export function createWeaveEmblem(hostEl) {
  if (!hostEl) {
    return { setVisible() {}, destroy() {} };
  }

  let canvas = hostEl.querySelector("canvas");
  if (!canvas) {
    canvas = document.createElement("canvas");
    canvas.className = "emblem-canvas";
    hostEl.appendChild(canvas);
  }
  const ctx = canvas.getContext("2d");
  const icon = buildExactWeaveIcon();

  const motionQuery = typeof window.matchMedia === "function"
    ? window.matchMedia("(prefers-reduced-motion: reduce)")
    : null;

  let isVisible = true;
  let rafId = 0;
  let startTs = 0;

  function resizeCanvasIfNeeded() {
    if (!ctx) return 460;
    const rect = hostEl.getBoundingClientRect();
    const cssSize = Math.max(200, Math.round(rect.width || hostEl.clientWidth || 460));
    const dpr = Math.min(2.5, window.devicePixelRatio || 1);
    const targetPx = Math.round(cssSize * dpr);
    if (canvas.width !== targetPx || canvas.height !== targetPx) {
      canvas.width = targetPx;
      canvas.height = targetPx;
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return cssSize;
  }

  function drawFrame(nowTs) {
    if (!ctx) return;
    const size = resizeCanvasIfNeeded();
    const half = size / 2;
    const reduced = Boolean(motionQuery && motionQuery.matches);
    const elapsedSec = reduced ? 0 : Math.max(0, (nowTs - startTs) / 1000);
    const cycleFrac = reduced
      ? 0.45
      : ((INITIAL_PHASE + elapsedSec / CYCLE_SEC) % 1 + 1) % 1;

    ctx.clearRect(0, 0, size, size);

    // Fill ~89% of the canvas height (~410px icon at 460px stage, ~3x original size)
    const iconScale = (size * 0.89) / 149.42;

    const windows = icon.paths.map((p) => {
      const w = computePathWindow(cycleFrac, p, reduced);
      const isFull = w.tail <= 0.001 && w.head >= 0.999;
      return {
        p,
        s0: w.tail * p.totalLen,
        s1: w.head * p.totalLen,
        isFull,
        wrapped: false,
        noCaps: false,
        mode: w.mode,
      };
    });

    renderWeaveEmblem(ctx, icon, { cx: half, cy: half, iconScale, windows });
  }

  function stopLoop() {
    if (rafId) {
      window.cancelAnimationFrame(rafId);
      rafId = 0;
    }
  }

  function shouldAnimate() {
    if (!isVisible) return false;
    if (document.visibilityState === "hidden") return false;
    if (motionQuery && motionQuery.matches) return false;
    return true;
  }

  function tick(ts) {
    if (!shouldAnimate()) {
      rafId = 0;
      drawFrame(ts);
      return;
    }
    if (!startTs) startTs = ts;
    drawFrame(ts);
    rafId = window.requestAnimationFrame(tick);
  }

  function syncAnimationLoop() {
    if (shouldAnimate()) {
      if (!rafId) {
        rafId = window.requestAnimationFrame(tick);
      }
    } else {
      stopLoop();
      if (isVisible && document.visibilityState !== "hidden") {
        drawFrame(performance.now());
      }
    }
  }

  function setVisible(visible) {
    isVisible = Boolean(visible);
    syncAnimationLoop();
  }

  function onVisibilityChange() {
    syncAnimationLoop();
  }

  function onMotionChange() {
    syncAnimationLoop();
  }

  function onResize() {
    if (!rafId) {
      drawFrame(performance.now());
    }
  }

  document.addEventListener("visibilitychange", onVisibilityChange);
  window.addEventListener("resize", onResize);
  if (motionQuery && typeof motionQuery.addEventListener === "function") {
    motionQuery.addEventListener("change", onMotionChange);
  }

  function destroy() {
    stopLoop();
    document.removeEventListener("visibilitychange", onVisibilityChange);
    window.removeEventListener("resize", onResize);
    if (motionQuery && typeof motionQuery.removeEventListener === "function") {
      motionQuery.removeEventListener("change", onMotionChange);
    }
  }

  syncAnimationLoop();

  return {
    setVisible,
    destroy,
  };
}

export { createWeaveEmblem as createWeaveCore };
