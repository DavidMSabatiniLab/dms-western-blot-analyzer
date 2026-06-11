import React, {
  useState, useRef, useEffect, useCallback, useMemo
} from 'react'
import Plotly from 'plotly.js'
import UTIF from 'utif'
import JSZip from 'jszip'

declare const __APP_VERSION__: string
// Display as "v1.0" — major.minor only (patch is for internal tracking)
const APP_VERSION = 'v' + __APP_VERSION__.split('.').slice(0, 2).join('.')

// ─── Types ────────────────────────────────────────────────────────────────────

type ConcentrationUnit = 'unit' | 'none' | 'nM' | 'uM' | 'mM' | 'mg/mL' | 'ug/mL' | 'ng/mL' | '%' | 'x' | 'min' | 'hr' | 'custom'
type FitType = '4pl' | '3pl' | 'linear' | 'log-linear'
type ChannelMode = 'avg' | 'lum' | 'r' | 'g' | 'b'

interface Lane {
  id: string; label: string; concentration: number | null
  unit: ConcentrationUnit; customUnit: string
  isNormRef: boolean; normGroup: number   // which ctrl group (1,2,...) this lane normalizes to
  active: boolean
  deleted?: boolean   // soft-deleted; hidden from analysis but restorable
  order: number | null   // display/plot order; null = unassigned (sorts last)
}

interface BandCenter {
  cx: number; cy: number
  rotation: number
}

interface Strip {
  id: string; name: string; color: string
  yCenter: number; xOffset: number; xTrimL: number; xTrimR: number; height: number
  boxW: number; boxH: number
  approved: boolean
  isNegCtrl: boolean
  isLoadingCtrl: boolean   // if true, this strip normalizes all other strips lane-by-lane
  bandCenters: (BandCenter | null)[]
  bgBox: { cx: number; cy: number } | null
}

interface ROI { x: number; y: number; w: number; h: number }

type QuantResult = {
  rawTotals: number[]      // inverted total intensity per band box (dark band = high value)
  bgTotal: number          // background box inverted total (0 if not used)
  bgSubValues: number[]    // background-subtracted values, before normalization
  signals: number[]        // final: bg-subtracted + normalized
}

type PlotAxisSettings = {
  yMin: number; yMax: number | null; yNdiv: number | null
  xMin: number | null; xMax: number | null; xNdiv: number | null
}
const defaultAxis: PlotAxisSettings = { yMin: 0, yMax: null, yNdiv: null, xMin: null, xMax: null, xNdiv: null }

interface StackImage {
  id: string
  fileName: string
  imgSrc: string
  loadedImg: HTMLImageElement | HTMLCanvasElement
  rawChannelR: Float32Array
  rawChannelG: Float32Array
  rawChannelB: Float32Array
  rawPixelW: number
  rawPixelH: number
  bitDepth: number
  isColorImage: boolean
  medianBrightness: number   // for polarity auto-detect on first load
}

// ─── Step guide (set to false to disable all step guidance) ───────────────────

const STEP_GUIDE_ENABLED = true

// ─── Context ──────────────────────────────────────────────────────────────────

const ExperimentNameContext = React.createContext('')

// ─── Constants ────────────────────────────────────────────────────────────────

const STRIP_COLORS = [
  '#22d3ee', '#f97316', '#4ade80', '#c084fc',
  '#fb7185', '#facc15', '#60a5fa', '#f472b6',
  '#a3e635', '#e879f9', '#34d399', '#fb923c'
]

// Per-series colors and marker symbols used in multi-group scatter plots
const SERIES_COLORS = ['#60a5fa', '#fb923c', '#4ade80', '#e879f9', '#fb7185', '#facc15', '#22d3ee', '#c084fc']
const SERIES_SYMBOLS = ['circle', 'square', 'diamond', 'triangle-up', 'cross', 'x', 'pentagon', 'star'] as const

type Series = { id: string; name: string }
const UNIT_OPTIONS: ConcentrationUnit[] = ['unit', 'none', 'nM', 'uM', 'mM', 'mg/mL', 'ug/mL', 'ng/mL', '%', 'x', 'min', 'hr', 'custom']
const CONC_UNITS = new Set(['nM', 'uM', 'mM', 'mg/mL', 'ug/mL', 'ng/mL'])
const TIME_UNITS = new Set(['min', 'hr'])

function uid() { return Math.random().toString(36).slice(2, 9) }

// ─── Signal processing helpers ────────────────────────────────────────────────

function smooth(arr: number[], win: number): number[] {
  const len = arr.length
  return arr.map((_, i) => {
    let s = 0
    for (let j = i - win; j <= i + win; j++) {
      // Mirror-reflect index so edges get a symmetric window
      let k = j
      if (k < 0) k = -k
      if (k >= len) k = 2 * (len - 1) - k
      k = Math.max(0, Math.min(len - 1, k))
      s += arr[k]
    }
    return s / (2 * win + 1)
  })
}

function rollingMin(arr: number[], radius: number): number[] {
  return arr.map((_, i) => {
    let min = Infinity
    for (let j = Math.max(0, i - radius); j <= Math.min(arr.length - 1, i + radius); j++) {
      if (arr[j] < min) min = arr[j]
    }
    return min
  })
}

// ─── Curve fitting ────────────────────────────────────────────────────────────

// Motulsky 4PL: y = Bottom + (Top − Bottom) / (1 + (EC50/x)^HillSlope)
// Reference: Motulsky & Christopoulos (2003), Fitting Models to Biological Data, Oxford Univ. Press
// HillSlope < 0 → inhibition (signal decreases with dose); Top > Bottom
// HillSlope > 0 → activation (signal increases with dose); Top > Bottom
function fourPL(x: number, bottom: number, top: number, ec50: number, hillSlope: number): number {
  const ratio = Math.max(ec50 / Math.max(x, 1e-300), 1e-300)
  const denom = 1 + Math.pow(ratio, hillSlope)
  return isFinite(denom) && denom !== 0 ? bottom + (top - bottom) / denom : bottom
}

// Simple OLS linear regression
function linReg(xs: number[], ys: number[]): { slope: number; intercept: number } | null {
  const n = xs.length; if (n < 2) return null
  let sx = 0, sy = 0, sxy = 0, sx2 = 0
  for (let i = 0; i < n; i++) { sx += xs[i]; sy += ys[i]; sxy += xs[i]*ys[i]; sx2 += xs[i]*xs[i] }
  const den = n*sx2 - sx*sx; if (Math.abs(den) < 1e-14) return null
  const slope = (n*sxy - sx*sy) / den
  return { slope, intercept: (sy - slope*sx) / n }
}

// 4PL fit (Motulsky form) using Levenberg-Marquardt with multi-start.
// Returns { bottom, top, ec50, hillSlope } matching the published equation.
function fit4PL(xs: number[], ys: number[]): { bottom: number; top: number; ec50: number; hillSlope: number } | null {
  if (xs.length < 4) return null

  const sorted = xs.map((x, i) => ({ x, y: ys[i] })).filter(p => p.x > 0).sort((p, q) => p.x - q.x)
  if (sorted.length < 3) return null

  // Detect direction: inhibition = signal decreases with dose (HillSlope < 0)
  const nThird = Math.max(1, Math.ceil(sorted.length / 3))
  const lowMean  = sorted.slice(0, nThird).reduce((s, p) => s + p.y, 0) / nThird
  const highMean = sorted.slice(-nThird).reduce((s, p) => s + p.y, 0) / nThird
  const inhibition = lowMean >= highMean
  const initHillSlope = inhibition ? -1.0 : 1.0

  // Top/Bottom: always Top > Bottom
  const bottom = Math.min(...ys), top = Math.max(...ys)
  if (Math.abs(top - bottom) < 1e-12) return null

  // Initial EC50: log-space interpolation where y crosses the midpoint (Top+Bottom)/2
  const midY = (top + bottom) / 2
  let ec50_0 = sorted[sorted.length - 1].x * 10
  for (let i = 0; i < sorted.length - 1; i++) {
    const { x: x0, y: y0 } = sorted[i], { x: x1, y: y1 } = sorted[i + 1]
    if ((y0 - midY) * (y1 - midY) <= 0) {
      const t = Math.abs(y1 - y0) > 1e-12 ? (midY - y0) / (y1 - y0) : 0.5
      ec50_0 = x0 * Math.pow(x1 / x0, Math.max(0, Math.min(1, t)))
      break
    }
  }
  const geoMean = Math.exp(sorted.reduce((s, p) => s + Math.log(p.x), 0) / sorted.length)

  // LM helpers
  const solve4 = (A: number[][], rhs: number[]): number[] | null => {
    const M = A.map((row, i) => [...row, rhs[i]])
    for (let col = 0; col < 4; col++) {
      let mx = col
      for (let r = col+1; r < 4; r++) if (Math.abs(M[r][col]) > Math.abs(M[mx][col])) mx = r
      ;[M[col], M[mx]] = [M[mx], M[col]]
      if (Math.abs(M[col][col]) < 1e-14) return null
      for (let r = 0; r < 4; r++) {
        if (r === col) continue
        const f = M[r][col] / M[col][col]
        for (let k = col; k <= 4; k++) M[r][k] -= f * M[col][k]
      }
    }
    return M.map((row, i) => row[4] / row[i])
  }
  const sse4 = (p: number[]) => xs.reduce((s, x, i) => { const e = ys[i] - fourPL(x, p[0], p[1], p[2], p[3]); return s + e*e }, 0)
  const runLM = (init: number[]): number[] => {
    let params = [...init]
    let lambda = 1e-3
    const res = (p: number[]) => xs.map((x, i) => ys[i] - fourPL(x, p[0], p[1], p[2], p[3]))
    const jac = (p: number[]) => {
      const h = 1e-7
      return Array.from({ length: 4 }, (_, j) => {
        const p1 = [...p]; p1[j] += h; const p2 = [...p]; p2[j] -= h
        return res(p1).map((v, i) => (v - res(p2)[i]) / (2*h))
      })
    }
    const sse = (r: number[]) => r.reduce((s, v) => s + v*v, 0)
    for (let iter = 0; iter < 200; iter++) {
      const r = res(params), J = jac(params)
      const JtJ = Array.from({ length: 4 }, (_, i) =>
        Array.from({ length: 4 }, (_, j) => J[i].reduce((s, _, k) => s + J[i][k]*J[j][k], 0)))
      const Jtr = J.map(Ji => Ji.reduce((s, v, k) => s + v*r[k], 0))
      const aug = JtJ.map((row, i) => row.map((v, j) => i === j ? v*(1+lambda) : v))
      const delta = solve4(aug, Jtr); if (!delta) break
      const [b0, t0, c0d, hs0] = params
      // ec50 must stay positive; hillSlope capped at ±10 (biologically extreme beyond that)
      const np = [b0+delta[0], t0+delta[1],
        Math.max(c0d+delta[2], 1e-12),
        Math.min(Math.max(hs0+delta[3], -10), 10)]
      if (sse(res(np)) < sse(r)) {
        params = np; lambda *= 0.3
        if (Math.max(...delta.map(Math.abs)) < 1e-10) break
      } else { lambda *= 3; if (lambda > 1e10) break }
    }
    return params
  }

  // Multi-start: vary EC50 initial value; also try opposite HillSlope sign as fallback
  const ecStarts = [ec50_0, ec50_0 * 5, ec50_0 / 5, geoMean].filter(c => isFinite(c) && c > 0)
  let best = runLM([bottom, top, Math.max(ecStarts[0], 1e-12), initHillSlope])
  let bestSSE = sse4(best)
  for (const c of ecStarts.slice(1)) {
    for (const hs of [initHillSlope, -initHillSlope]) {
      const p = runLM([bottom, top, c, hs])
      const s = sse4(p)
      if (s < bestSSE) { best = p; bestSSE = s }
    }
  }
  return { bottom: best[0], top: best[1], ec50: Math.max(best[2], 1e-12), hillSlope: best[3] }
}

// 3PL: bottom fixed at 0. Initial EC50 from midpoint crossing, then iterative refinement.
function fit3PL(xs: number[], ys: number[]): { a: number; c: number; b: number } | null {
  if (xs.length < 3) return null
  let a = Math.max(...ys) * 1.05; if (a < 1e-12) return null

  // Initial EC50: find where y crosses a/2 (midpoint with bottom=0)
  const sorted = xs.map((x, i) => ({ x, y: ys[i] }))
    .filter(p => p.x > 0).sort((p, q) => p.x - q.x)
  const midY = a / 2
  let c = sorted[sorted.length - 1].x * 10
  for (let i = 0; i < sorted.length - 1; i++) {
    const { x: x0, y: y0 } = sorted[i], { x: x1, y: y1 } = sorted[i + 1]
    if ((y0 - midY) * (y1 - midY) <= 0) {
      const t = Math.abs(y1 - y0) > 1e-12 ? (midY - y0) / (y1 - y0) : 0.5
      c = x0 * Math.pow(x1 / x0, Math.max(0, Math.min(1, t)))
      break
    }
  }
  let b = 1

  // Iterative log-linearization refinement (uses eps=5% to avoid extreme-point bias)
  for (let iter = 0; iter < 15; iter++) {
    const eps = a * 0.05
    const lxs: number[] = [], lys: number[] = []
    for (let i = 0; i < xs.length; i++) {
      if (xs[i] <= 0 || ys[i] >= a - eps || ys[i] <= eps) continue
      lxs.push(Math.log(xs[i])); lys.push(Math.log(a / ys[i] - 1))
    }
    if (lxs.length < 2) break
    const reg = linReg(lxs, lys); if (!reg || Math.abs(reg.slope) < 1e-10) break
    b = Math.min(Math.abs(reg.slope), 10)
    const nc = Math.exp(-reg.intercept / reg.slope)
    if (nc <= 0 || !isFinite(nc)) break
    c = nc
    const ws = xs.map(x => 1 / (1 + Math.pow(Math.max(x, 1e-100)/c, b)))
    const sww = ws.reduce((s, w) => s + w*w, 0)
    const syw = ys.reduce((s, y, i) => s + y*ws[i], 0)
    if (sww > 1e-12) a = Math.max(Math.max(...ys), syw / sww)
  }
  if (!isFinite(c) || !isFinite(b) || c <= 0) return null
  return { a, c, b }
}

// Linear: y = m*x + b
function fitLinear(xs: number[], ys: number[]): { m: number; b: number } | null {
  if (xs.length < 2) return null
  const n = xs.length
  const sx = xs.reduce((a, v) => a + v, 0), sy = ys.reduce((a, v) => a + v, 0)
  const sxy = xs.reduce((a, v, i) => a + v * ys[i], 0)
  const sx2 = xs.reduce((a, v) => a + v * v, 0)
  const den = n * sx2 - sx * sx
  if (Math.abs(den) < 1e-12) return null
  const m = (n * sxy - sx * sy) / den
  return { m, b: (sy - m * sx) / n }
}

// Log-linear: linear regression of y on log10(x)
function fitLogLinear(xs: number[], ys: number[]): { m: number; b: number } | null {
  const pos = xs.map((x, i) => x > 0 ? i : -1).filter(i => i >= 0)
  if (pos.length < 2) return null
  return fitLinear(pos.map(i => Math.log10(xs[i])), pos.map(i => ys[i]))
}

// ─── TIFF encoder (minimal uncompressed, 8- or 16-bit grayscale or RGB) ──────
function encodeTIFF(
  pixels: Uint16Array | Uint8Array,
  width: number, height: number,
  samplesPerPixel: number,
  bitsPerSample: number
): ArrayBuffer {
  const isRGB = samplesPerPixel === 3
  const bytesPerSample = bitsPerSample / 8
  const imageDataSize = width * height * samplesPerPixel * bytesPerSample

  // Layout: 8-byte header | IFD | [RGB BitsPerSample extra bytes] | image data
  const numEntries = 9
  const ifdOffset = 8
  const ifdSize = 2 + numEntries * 12 + 4   // count + entries + next-IFD ptr

  let extraPos = ifdOffset + ifdSize
  const bpsOffset = extraPos                  // where BitsPerSample array goes (RGB only)
  if (isRGB) extraPos += 6                    // 3 × uint16
  if (extraPos % 2 !== 0) extraPos += 1       // keep imageOffset 2-byte aligned
  const imageOffset = extraPos

  const buf = new ArrayBuffer(imageOffset + imageDataSize)
  const v = new DataView(buf)

  // Header — little-endian
  v.setUint16(0, 0x4949, true); v.setUint16(2, 42, true); v.setUint32(4, ifdOffset, true)

  let p = ifdOffset
  v.setUint16(p, numEntries, true); p += 2

  const short = (tag: number, val: number) => {
    v.setUint16(p, tag, true); v.setUint16(p+2, 3, true); v.setUint32(p+4, 1, true)
    v.setUint16(p+8, val, true); v.setUint16(p+10, 0, true); p += 12
  }
  const long = (tag: number, val: number) => {
    v.setUint16(p, tag, true); v.setUint16(p+2, 4, true); v.setUint32(p+4, 1, true)
    v.setUint32(p+8, val, true); p += 12
  }
  const multiShort = (tag: number, count: number, offset: number) => {
    v.setUint16(p, tag, true); v.setUint16(p+2, 3, true); v.setUint32(p+4, count, true)
    v.setUint32(p+8, offset, true); p += 12
  }

  // IFD entries — must be in ascending tag order
  long(256, width)                                          // ImageWidth
  long(257, height)                                         // ImageLength
  if (isRGB) multiShort(258, 3, bpsOffset)                  // BitsPerSample (3 values)
  else       short(258, bitsPerSample)                      // BitsPerSample (inline)
  short(259, 1)                                             // Compression: none
  short(262, isRGB ? 2 : 1)                                 // PhotometricInterpretation
  long(273, imageOffset)                                    // StripOffsets
  short(277, samplesPerPixel)                               // SamplesPerPixel
  long(278, height)                                         // RowsPerStrip = full height
  long(279, imageDataSize)                                  // StripByteCounts
  v.setUint32(p, 0, true)                                   // next IFD = none

  // BitsPerSample array for RGB
  if (isRGB) {
    v.setUint16(bpsOffset,   bitsPerSample, true)
    v.setUint16(bpsOffset+2, bitsPerSample, true)
    v.setUint16(bpsOffset+4, bitsPerSample, true)
  }

  // Pixel data
  if (bitsPerSample === 16) {
    new Uint16Array(buf, imageOffset).set(pixels as Uint16Array)
  } else {
    new Uint8Array(buf, imageOffset).set(pixels as Uint8Array)
  }
  return buf
}

// ─── Band detection ───────────────────────────────────────────────────────────

function detectBandInLane(
  ctx: CanvasRenderingContext2D,
  rx: number, ry: number, rw: number, rh: number,
  invertBands: boolean = true
): { centerY: number; bandH: number; centerX: number; bandW: number } | null {
  const x0 = Math.max(0, Math.round(rx))
  const y0 = Math.max(0, Math.round(ry))
  const x1 = Math.min(ctx.canvas.width - 1, Math.round(rx + rw) - 1)
  const y1 = Math.min(ctx.canvas.height - 1, Math.round(ry + rh) - 1)
  if (x1 - x0 < 2 || y1 - y0 < 2) return null

  const cols = x1 - x0 + 1
  const rows = y1 - y0 + 1
  const data = ctx.getImageData(x0, y0, cols, rows).data

  const gray = (row: number, col: number): number => {
    const i = (row * cols + col) * 4
    return (data[i] + data[i + 1] + data[i + 2]) / 3
  }

  const rowMeans: number[] = []
  for (let row = 0; row < rows; row++) {
    let s = 0
    for (let col = 0; col < cols; col++) s += gray(row, col)
    rowMeans.push(s / cols)
  }
  // Auto-detect band polarity from the median pixel brightness of this lane region.
  // Light-background lanes (median > 127) have dark bands → invert so bands become peaks.
  // Dark-background lanes (median < 127) have bright bands → don't invert.
  // This handles PNG film scans and TIFF chemiluminescence images automatically,
  // including blank lanes (which correctly return null with no false peaks).
  const sortedMeans = [...rowMeans].sort((a, b) => a - b)
  const medianBrightness = sortedMeans[Math.floor(sortedMeans.length / 2)]
  const useInvert = medianBrightness > 127

  const sig = useInvert ? rowMeans.map(v => 255 - v) : rowMeans
  const vSmooth = smooth(sig, Math.max(1, Math.floor(rows / 30)))
  const baseline = rollingMin(vSmooth, Math.floor(rows * 0.35))
  const vProfile = vSmooth.map((v, i) => Math.max(0, v - baseline[i]))

  let peakRow = 0
  for (let i = 0; i < vProfile.length; i++) {
    if (vProfile[i] > vProfile[peakRow]) peakRow = i
  }
  if (vProfile[peakRow] < 4) return null

  // Measure band extent on raw vSmooth (not background-subtracted) using a
  // background-relative threshold at 25% above background. This mirrors how
  // bandW is measured on raw colMeans, and avoids the baseline-subtraction
  // effect that artificially narrows the FWHM on the vertical profile.
  const vRawThresh = baseline[peakRow] + vProfile[peakRow] * 0.25
  let topRow = peakRow, botRow = peakRow
  while (topRow > 0 && vSmooth[topRow] > vRawThresh) topRow--
  while (botRow < rows - 1 && vSmooth[botRow] > vRawThresh) botRow++

  const bandH = Math.max(4, botRow - topRow)
  const centerY = y0 + (topRow + botRow) / 2

  const colMeans: number[] = []
  for (let col = 0; col < cols; col++) {
    let s = 0
    for (let row = topRow; row <= botRow; row++) s += (useInvert ? 255 - gray(row, col) : gray(row, col))
    colMeans.push(s / Math.max(1, botRow - topRow + 1))
  }
  const hSmooth = smooth(colMeans, Math.max(1, Math.floor(cols / 20)))
  const hMax = Math.max(...hSmooth)

  // Always use the lane column center for cx — detecting x from signal is unreliable
  // for faint bands (adjacent-lane bleed-in dominates), causing boxes to shift into
  // the wrong lane. bandW is still measured from the horizontal profile for box sizing.
  const centerX = x0 + cols / 2
  let leftCol = 0, rightCol = cols - 1
  const hMin = Math.min(...hSmooth)
  if (hMax - hMin > 4) {
    let peakCol = 0
    for (let i = 0; i < hSmooth.length; i++) {
      if (hSmooth[i] > hSmooth[peakCol]) peakCol = i
    }
    // Use 25% above-background threshold (same approach as bandH) rather than
    // 50% of absolute peak — gives wider, more accurate boxes for broad bands.
    const hThresh = hMin + (hMax - hMin) * 0.25
    leftCol = peakCol; rightCol = peakCol
    while (leftCol > 0 && hSmooth[leftCol] > hThresh) leftCol--
    while (rightCol < cols - 1 && hSmooth[rightCol] > hThresh) rightCol++
  }

  return { centerY, bandH, centerX, bandW: Math.max(4, rightCol - leftCol) }
}

// Find the x-center of each of the N lanes by detecting peaks in the strip's
// horizontal signal profile (averaged vertically across the full strip height).
// For lanes with visible bands, snaps boxes to the actual band positions rather
// than assuming they fill edge-to-edge. For faint/blank lanes, interpolates
// between or extrapolates from the successfully detected neighbors.
function findLaneCenters(
  ctx: CanvasRenderingContext2D,
  lx: number, ly: number, lw: number, lh: number,
  n: number, laneW: number
): number[] {
  const evenSpacing = Array.from({ length: n }, (_, i) => lx + (i + 0.5) * (lw / n))
  if (n < 2) return evenSpacing

  const x0 = Math.max(0, Math.round(lx))
  const y0 = Math.max(0, Math.round(ly))
  const x1 = Math.min(ctx.canvas.width - 1, Math.round(lx + lw) - 1)
  const y1 = Math.min(ctx.canvas.height - 1, Math.round(ly + lh) - 1)
  if (x1 - x0 < n || y1 - y0 < 2) return evenSpacing

  const cols = x1 - x0 + 1
  const rows = y1 - y0 + 1
  const data = ctx.getImageData(x0, y0, cols, rows).data

  const gray = (row: number, col: number): number => {
    const idx = (row * cols + col) * 4
    return (data[idx] + data[idx + 1] + data[idx + 2]) / 3
  }

  // Column means across full strip height
  const rawMeans: number[] = []
  for (let c = 0; c < cols; c++) {
    let s = 0
    for (let r = 0; r < rows; r++) s += gray(r, c)
    rawMeans.push(s / rows)
  }

  // Auto-detect polarity (dark bands on light bg → invert so bands are peaks)
  const sortedMeans = [...rawMeans].sort((a, b) => a - b)
  const medBright = sortedMeans[Math.floor(sortedMeans.length / 2)]
  const useInvert = medBright > 127
  const profile = useInvert ? rawMeans.map(v => 255 - v) : rawMeans

  // Smooth with ~1/4 lane-width kernel
  const smoothed = smooth(profile, Math.max(1, Math.floor(laneW / 4)))

  // Find all local maxima, using plateau midpoints to avoid left-bias from >= comparison
  const peaks: { col: number; val: number }[] = []
  let c = 1
  while (c < cols - 1) {
    if (smoothed[c] >= smoothed[c - 1] && smoothed[c] >= smoothed[c + 1]) {
      const peakVal = smoothed[c]
      let r = c
      // Extend rightward across any flat plateau at this height
      while (r + 1 < cols - 1 && Math.abs(smoothed[r + 1] - peakVal) < 0.001) r++
      // Use midpoint of plateau so edge peaks are not biased left
      peaks.push({ col: Math.round((c + r) / 2), val: peakVal })
      c = r + 1
    } else {
      c++
    }
  }

  // Filter noise BEFORE greedy selection: keep only peaks with signal ≥ 25% of the
  // strongest peak. Noise in empty lanes is typically far below this. Filtering first
  // prevents noise peaks from filling greedy slots and triggering the early-return path,
  // which would bypass all interpolation/extrapolation for strips with missing bands.
  peaks.sort((a, b) => b.val - a.val)
  const maxPeakVal = peaks.length > 0 ? peaks[0].val : 0
  const signalPeaks = maxPeakVal > 0 ? peaks.filter(p => p.val >= maxPeakVal * 0.25) : peaks

  // Greedily pick up to N strongest signal peaks, each at least half a lane-width apart
  const minSep = Math.max(2, Math.floor(laneW * 0.5))
  const selected: number[] = []
  for (const p of signalPeaks) {
    if (selected.every(s => Math.abs(s - p.col) >= minSep)) {
      selected.push(p.col)
      if (selected.length === n) break
    }
  }

  if (selected.length === 0) return evenSpacing
  selected.sort((a, b) => a - b)

  // All N peaks found — use them directly
  if (selected.length === n) return selected.map(c => x0 + c)

  // Partial match: assign found peaks to their closest lane slots using
  // even-spacing as a reference, then fill gaps.
  const evenCols = Array.from({ length: n }, (_, i) => cols * (i + 0.5) / n)
  const assigned = new Map<number, number>()
  const usedSlots = new Set<number>()
  for (const peakCol of selected) {
    let bestSlot = -1, bestDist = Infinity
    for (let i = 0; i < n; i++) {
      if (usedSlots.has(i)) continue
      const dist = Math.abs(peakCol - evenCols[i])
      if (dist < bestDist && dist < laneW * 0.75) { bestDist = dist; bestSlot = i }
    }
    if (bestSlot >= 0) { assigned.set(bestSlot, peakCol); usedSlots.add(bestSlot) }
  }

  if (assigned.size < 2) return evenSpacing

  const assignedSlots = [...assigned.keys()].sort((a, b) => a - b)
  const result: number[] = new Array(n).fill(0)
  for (const [slot, col] of assigned) result[slot] = x0 + col

  // Anchor positions: estimated center of lane 0 and lane n-1 based on strip width.
  // These anchor the extrapolation so that missing lanes at the ends of a strip are
  // placed using the strip geometry rather than blindly projecting the detected spacing.
  const leftAnchor  = lx + lw / (2 * n)             // estimated center of lane 0
  const rightAnchor = lx + lw - lw / (2 * n)        // estimated center of lane n-1

  for (let i = 0; i < n; i++) {
    if (assigned.has(i)) continue
    const left  = assignedSlots.filter(s => s < i)
    const right = assignedSlots.filter(s => s > i)
    if (left.length > 0 && right.length > 0) {
      // Interpolate between nearest detected neighbours
      const sl = left[left.length - 1], sr = right[0]
      const t = (i - sl) / (sr - sl)
      result[i] = result[sl] + t * (result[sr] - result[sl])
    } else if (left.length > 0) {
      // Extrapolate rightward: space evenly from last detected band to strip right edge
      const lastSlot = assignedSlots[assignedSlots.length - 1]
      const anchor = Math.max(result[lastSlot] + laneW * 0.5, rightAnchor)
      const spacing = (anchor - result[lastSlot]) / (n - 1 - lastSlot)
      result[i] = result[lastSlot] + (i - lastSlot) * spacing
    } else {
      // Extrapolate leftward: space evenly from strip left edge to first detected band
      const firstSlot = assignedSlots[0]
      const anchor = Math.min(result[firstSlot] - laneW * 0.5, leftAnchor)
      const spacing = (result[firstSlot] - anchor) / firstSlot
      result[i] = result[firstSlot] - (firstSlot - i) * spacing
    }
  }

  return result
}

// ─── Pixel quantitation ───────────────────────────────────────────────────────

// ─── Pixel quantitation ───────────────────────────────────────────────────────
// Works on a normalized Float32Array (0–1) at full image resolution.
// Preserves 16-bit precision when loaded from a TIFF.

function bilinearSample(pixels: Float32Array, pw: number, ph: number, x: number, y: number): number {
  x = Math.max(0, Math.min(pw - 1.001, x))
  y = Math.max(0, Math.min(ph - 1.001, y))
  const x0 = Math.floor(x), y0 = Math.floor(y)
  const fx = x - x0, fy = y - y0
  const tl = pixels[y0 * pw + x0]
  const tr = pixels[y0 * pw + Math.min(x0 + 1, pw - 1)]
  const bl = pixels[Math.min(y0 + 1, ph - 1) * pw + x0]
  const br = pixels[Math.min(y0 + 1, ph - 1) * pw + Math.min(x0 + 1, pw - 1)]
  return tl * (1 - fx) * (1 - fy) + tr * fx * (1 - fy) + bl * (1 - fx) * fy + br * fx * fy
}

// Sum intensity over a (possibly rotated) box. invertSignal=true for dark-on-light images.
function rotatedBoxTotal(
  pixels: Float32Array, pw: number, ph: number,
  cx: number, cy: number, w: number, h: number,
  rotation: number, invertSignal: boolean
): number {
  const rad = rotation * Math.PI / 180
  const cosA = Math.cos(rad), sinA = Math.sin(rad)
  const halfW = w / 2, halfH = h / 2
  const cols = Math.ceil(w), rows = Math.ceil(h)
  let sum = 0
  for (let row = 0; row < rows; row++) {
    for (let col = 0; col < cols; col++) {
      const lx = col + 0.5 - halfW
      const ly = row + 0.5 - halfH
      const ix = cx + lx * cosA - ly * sinA
      const iy = cy + lx * sinA + ly * cosA
      const v = bilinearSample(pixels, pw, ph, ix, iy)
      sum += invertSignal ? (1 - v) : v
    }
  }
  return sum
}

// ─── Stack image builder ───────────────────────────────────────────────────────
// Standalone async helper — extracts pixel channels from a File and returns one
// StackImage per image (multi-page TIFFs produce one entry per page).

async function buildStackImages(file: File): Promise<StackImage[]> {
  const baseName = file.name.replace(/\.[^/.]+$/, '')
  const isTiff = /\.(tif{1,2})$/i.test(file.name)

  if (isTiff) {
    const buffer = await file.arrayBuffer()
    const headerBytes = new Uint8Array(buffer, 0, 2)
    const isLE = headerBytes[0] === 0x49 && headerBytes[1] === 0x49
    const ifds = UTIF.decode(buffer)
    if (!ifds?.length) throw new Error('UTIF found no IFDs in this file')
    const pageCount = ifds.length
    const result: StackImage[] = []

    for (let pageIdx = 0; pageIdx < pageCount; pageIdx++) {
      UTIF.decodeImage(buffer, ifds[pageIdx], ifds)
      const ifd = ifds[pageIdx]
      if (!ifd.data?.length) throw new Error(`Page ${pageIdx + 1}: UTIF decodeImage produced no pixel data`)
      const w = ifd.width, h = ifd.height
      if (!w || !h) throw new Error(`Page ${pageIdx + 1}: Invalid TIFF dimensions: ${w}×${h}`)

      const bps = ifd.t258?.[0] ?? 8
      const spp = ifd.t277?.[0] ?? 1
      const maxVal = Math.pow(2, bps) - 1
      const bytesPerSample = bps <= 8 ? 1 : 2
      const bytesPerPixel = bytesPerSample * spp
      const src = ifd.data
      const r_ch = new Float32Array(w * h)
      const g_ch = new Float32Array(w * h)
      const b_ch = new Float32Array(w * h)

      if (bps <= 8) {
        for (let i = 0; i < w * h; i++) {
          const off = i * bytesPerPixel
          if (spp === 1) { r_ch[i] = g_ch[i] = b_ch[i] = src[off] / maxVal }
          else { r_ch[i] = src[off] / maxVal; g_ch[i] = src[off + 1] / maxVal; b_ch[i] = src[off + 2] / maxVal }
        }
      } else {
        const dv = new DataView(src.buffer, src.byteOffset, src.byteLength)
        for (let i = 0; i < w * h; i++) {
          const byteOff = i * bytesPerPixel
          if (spp === 1) { r_ch[i] = g_ch[i] = b_ch[i] = dv.getUint16(byteOff, isLE) / maxVal }
          else {
            r_ch[i] = dv.getUint16(byteOff, isLE) / maxVal
            g_ch[i] = dv.getUint16(byteOff + bytesPerSample, isLE) / maxVal
            b_ch[i] = dv.getUint16(byteOff + 2 * bytesPerSample, isLE) / maxVal
          }
        }
      }

      const pixCount = w * h
      const sorted = Float32Array.from(r_ch).sort()
      const offCanvas = document.createElement('canvas')
      offCanvas.width = w; offCanvas.height = h
      const ctx2d = offCanvas.getContext('2d')!
      const imageData = ctx2d.createImageData(w, h)
      // Linear mapping: raw 0–1 float → 0–255 display, no stretch.
      // User applies levels via the Levels editor after loading.
      for (let i = 0; i < pixCount; i++) {
        const vR = Math.max(0, Math.min(255, r_ch[i] * 255)) | 0
        const base = i * 4
        imageData.data[base] = vR
        imageData.data[base + 1] = spp > 1 ? (Math.max(0, Math.min(255, g_ch[i] * 255)) | 0) : vR
        imageData.data[base + 2] = spp > 1 ? (Math.max(0, Math.min(255, b_ch[i] * 255)) | 0) : vR
        imageData.data[base + 3] = 255
      }
      ctx2d.putImageData(imageData, 0, 0)

      const fileName = pageCount > 1 ? `${baseName} (page ${pageIdx + 1})` : baseName
      const dataUrl = offCanvas.toDataURL()
      result.push({
        id: uid(),
        fileName,
        imgSrc: dataUrl,
        loadedImg: offCanvas,
        rawChannelR: r_ch, rawChannelG: g_ch, rawChannelB: b_ch,
        rawPixelW: w, rawPixelH: h,
        bitDepth: bps, isColorImage: spp > 1,
        medianBrightness: sorted[Math.floor(pixCount * 0.5)],
      })
    }
    return result
  }

  // PNG / JPG — use FileReader to get a stable data URL before decoding.
  // URL.createObjectURL can fail silently on iOS Safari when loading photos
  // from the photo library (security restrictions on blob URLs + getImageData).
  // FileReader.readAsDataURL is the reliable cross-platform approach.
  return new Promise((resolve, reject) => {
    const reader = new FileReader()
    reader.onerror = () => reject(new Error('Could not read image file'))
    reader.onload = (readerEvent) => {
      try {
        const dataUrl = readerEvent.target!.result as string
        const img = new Image()
        img.onload = () => {
          try {
            const w = img.naturalWidth, h = img.naturalHeight
            if (!w || !h) { reject(new Error('Image loaded but has zero dimensions')); return }
            // Downscale if image is too large for mobile canvas limits (max ~16MP)
            const MAX_PX = 16_000_000
            const scale = (w * h > MAX_PX) ? Math.sqrt(MAX_PX / (w * h)) : 1
            const dw = Math.floor(w * scale), dh = Math.floor(h * scale)
            const offCanvas = document.createElement('canvas')
            offCanvas.width = dw; offCanvas.height = dh
            const ctx = offCanvas.getContext('2d')
            if (!ctx) { reject(new Error('Could not create canvas context — image may be too large for this device')); return }
            ctx.drawImage(img, 0, 0, dw, dh)
            const data = ctx.getImageData(0, 0, dw, dh).data
            const r_ch = new Float32Array(dw * dh)
            const g_ch = new Float32Array(dw * dh)
            const b_ch = new Float32Array(dw * dh)
            for (let i = 0; i < dw * dh; i++) {
              r_ch[i] = data[i * 4] / 255
              g_ch[i] = data[i * 4 + 1] / 255
              b_ch[i] = data[i * 4 + 2] / 255
            }
            const r_sorted = Float32Array.from(r_ch).sort()
            resolve([{
              id: uid(),
              fileName: baseName,
              imgSrc: offCanvas.toDataURL(),
              loadedImg: offCanvas,
              rawChannelR: r_ch, rawChannelG: g_ch, rawChannelB: b_ch,
              rawPixelW: dw, rawPixelH: dh,
              bitDepth: 8, isColorImage: true,
              medianBrightness: r_sorted[Math.floor(dw * dh * 0.5)],
            }])
          } catch (err) {
            reject(err instanceof Error ? err : new Error(String(err)))
          }
        }
        img.onerror = () => reject(new Error('Could not decode image — check that it is a valid PNG, JPG, or TIFF'))
        img.src = dataUrl
      } catch (err) {
        reject(err instanceof Error ? err : new Error(String(err)))
      }
    }
    reader.readAsDataURL(file)
  })
}

// Recomputes all image canvases using a shared normalization range so that
// relative brightness differences between exposures are preserved in the display.
// Raw channel data (0-1 float) is unchanged — only loadedImg and imgSrc are updated.
// Single-image stacks are returned unchanged (per-image normalization is fine there).
function renormalizeForStack(images: StackImage[]): StackImage[] {
  if (images.length <= 1) return images
  return images.map(si => {
    const { rawChannelR: r_ch, rawChannelG: g_ch, rawChannelB: b_ch } = si
    const w = si.rawPixelW, h = si.rawPixelH
    const spp = si.isColorImage ? 3 : 1
    const pixCount = w * h
    const offCanvas = document.createElement('canvas')
    offCanvas.width = w; offCanvas.height = h
    const ctx2d = offCanvas.getContext('2d')!
    const imageData = ctx2d.createImageData(w, h)
    for (let i = 0; i < pixCount; i++) {
      const vR = Math.max(0, Math.min(255, r_ch[i] * 255)) | 0
      const base = i * 4
      imageData.data[base] = vR
      imageData.data[base + 1] = spp > 1 ? (Math.max(0, Math.min(255, g_ch[i] * 255)) | 0) : vR
      imageData.data[base + 2] = spp > 1 ? (Math.max(0, Math.min(255, b_ch[i] * 255)) | 0) : vR
      imageData.data[base + 3] = 255
    }
    ctx2d.putImageData(imageData, 0, 0)
    return { ...si, loadedImg: offCanvas, imgSrc: offCanvas.toDataURL() }
  })
}

// ─── App ──────────────────────────────────────────────────────────────────────

type Step = 1 | 2 | 3

export default function App() {

  const [experimentName, setExperimentName] = useState('')
  const [imgSrc, setImgSrc] = useState<string | null>(null)
  const [imgFileName, setImgFileName] = useState('untitled')
  const [imgW, setImgW] = useState(0)
  const [imgH, setImgH] = useState(0)
  const [canvasScrollLeft, setCanvasScrollLeft] = useState(0)
  const [rawChannelR, setRawChannelR] = useState<Float32Array | null>(null)
  const [rawChannelG, setRawChannelG] = useState<Float32Array | null>(null)
  const [rawChannelB, setRawChannelB] = useState<Float32Array | null>(null)
  const [rawPixelW, setRawPixelW] = useState(0)
  const [rawPixelH, setRawPixelH] = useState(0)
  const [bitDepth, setBitDepth] = useState(8)
  const [isColorImage, setIsColorImage] = useState(false)
  const [channelMode, setChannelMode] = useState<ChannelMode>('avg')
  const [invertSignal, setInvertSignal] = useState(true)  // true = dark bands on light background
  const [uploadError, setUploadError] = useState<string | null>(null)
  const mobileFileInputRef = useRef<HTMLInputElement>(null)
  const mobileUploadHandlerRef = useRef<() => void>(() => {})
  const [roiWasCropped, setRoiWasCropped] = useState(false)
  const [preCropSnapshot, setPreCropSnapshot] = useState<{
    imgSrc: string; loadedImg: HTMLImageElement | HTMLCanvasElement
    rawChannelR: Float32Array | null; rawChannelG: Float32Array | null; rawChannelB: Float32Array | null
    rawPixelW: number; rawPixelH: number; imgW: number; imgH: number
    stackImages: StackImage[]
  } | null>(null)
  const loadedImgRef = useRef<HTMLImageElement | HTMLCanvasElement | null>(null)
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const containerRef = useRef<HTMLDivElement>(null)
  const measureRef = useRef<HTMLDivElement>(null)
  const canvasScrollWrapRef = useRef<HTMLDivElement>(null)
  const tablesRef = useRef<HTMLDivElement>(null)
  const [rawContainerW, setRawContainerW] = useState(800)
  const [containerH, setContainerH] = useState(900)

  const [step, setStep] = useState<Step>(1)
  const [isMobile, setIsMobile] = useState(() => window.innerWidth < 768)
  useEffect(() => {
    const onResize = () => setIsMobile(window.innerWidth < 768)
    window.addEventListener('resize', onResize)
    return () => window.removeEventListener('resize', onResize)
  }, [])
  const [mobileTab, setMobileTab] = useState<'sidebar' | 'canvas' | 'plots'>('sidebar')
  const [roi, setRoi] = useState<ROI | null>(null)
  const [antibodyInput, setAntibodyInput] = useState('')
  const [strips, setStrips] = useState<Strip[]>([])
  const [lanes, setLanes] = useState<Lane[]>([])

  const [activeStripId, setActiveStripId] = useState<string | null>(null)
  const [selectedBand, setSelectedBand] = useState<{ stripId: string; gi: number } | null>(null)
  const [selectedBgStrip, setSelectedBgStrip] = useState<string | null>(null)
  const [bgDrawStrip, setBgDrawStrip] = useState<string | null>(null)
  const [plotsExpanded, setPlotsExpanded] = useState(false)
  const [showInstructions, setShowInstructions] = useState(false)
  const [zipFilenameEditing, setZipFilenameEditing] = useState<string | null>(null)
  const [exportInverted, setExportInverted] = useState(false)
  const [detecting, setDetecting] = useState(false)
  const [bandPadding, setBandPadding] = useState(18)
  const [brightness, setBrightness] = useState(100)
  const [contrast, setContrast] = useState(100)
  const [levelLo, setLevelLo] = useState(0)
  const [levelMid, setLevelMid] = useState(128)
  const [levelHi, setLevelHi] = useState(255)
  const [invertDisplay, setInvertDisplay] = useState(false)
  const [viewOriginal, setViewOriginal] = useState(false)
  const [zoomPct, setZoomPct] = useState(100)
  const [showSaturation, setShowSaturation] = useState(false)
  const [adjustedImgVersion, setAdjustedImgVersion] = useState(0)
  const [useBgSubtract, setUseBgSubtract] = useState(false)
  const [showDoseResponse, setShowDoseResponse] = useState(false)
  const [plotType, setPlotType] = useState<'scatter' | 'bar'>('scatter')
  const [fitType, setFitType] = useState<FitType>('4pl')
  const [xAxisLabel, setXAxisLabel] = useState('')
  const [yAxisLabel, setYAxisLabel] = useState('')
  const [overlapPlots, setOverlapPlots] = useState(false)
  const [overlapStrips, setOverlapStrips] = useState<string[]>([])
  const [overlapGroups, setOverlapGroups] = useState(true)
  const [connectLines, setConnectLines] = useState(false)
  const [seriesList, setSeriesList] = useState<Series[]>([])
  const [plotAxisSettings, setPlotAxisSettings] = useState<Map<string, PlotAxisSettings>>(new Map())
  const [saveModalOpen, setSaveModalOpen] = useState(false)
  const [saveFileName, setSaveFileName] = useState('')
  const [stackImages, setStackImages] = useState<StackImage[]>([])
  const [currentStackIdx, setCurrentStackIdx] = useState(0)
  const [stripSelection, setStripSelection] = useState<Map<string, string>>(new Map()) // stripId → stackImage.id

  type DragState =
    | { type: 'roi'; x0: number; y0: number; x1: number; y1: number }
    | { type: 'roi-resize'; edge: 'top' | 'bottom' | 'left' | 'right'; origRoi: ROI; startIX: number; startIY: number }
    | { type: 'strip-move'; id: string; startIX: number; startIY: number; origXOffset: number; origYCenter: number }
    | { type: 'strip-resize'; id: string; edge: 'top' | 'bottom' | 'left' | 'right'; startIX: number; startIY: number; origTop: number; origBottom: number; origXTrimL: number; origXTrimR: number }
    | { type: 'band-move'; stripId: string; gi: number; startIX: number; startIY: number; origCX: number; origCY: number }
    | { type: 'band-resize'; stripId: string; startIX: number; startIY: number; origW: number; origH: number }
    | { type: 'band-rotate'; stripId: string; gi: number; bcx: number; bcy: number; startMouseAngle: number; origRotation: number }
    | { type: 'bg-move'; stripId: string; startIX: number; startIY: number; origCX: number; origCY: number }
    | { type: 'bg-draw'; stripId: string; x0: number; y0: number; x1: number; y1: number }

  const [drag, setDrag] = useState<DragState | null>(null)
  // Preview position for bg-box drag — updated every mousemove without touching strips state,
  // so quantitation memos don't recompute during drag. Committed to strips on mouseup.
  const bgBoxPreviewRef = useRef<{ stripId: string; cx: number; cy: number } | null>(null)
  const [bgPreviewTick, setBgPreviewTick] = useState(0)
  const bandDragPreviewRef = useRef<
    | { type: 'move'; stripId: string; gi: number; cx: number; cy: number }
    | { type: 'resize'; stripId: string; boxW: number; boxH: number }
    | { type: 'rotate'; stripId: string; gi: number; rotation: number }
    | null
  >(null)
  const [bandPreviewTick, setBandPreviewTick] = useState(0)

  // Keep seriesList in sync with the number of ctrl groups in lanes.
  // Names the user has already typed are preserved; only length is adjusted.
  // Skipped during load so that saved series names are not overwritten.
  useEffect(() => {
    if (skipDetectionRef.current) return
    const ctrlCount = lanes.filter(l => l.isNormRef).length
    setSeriesList(prev => {
      if (prev.length === ctrlCount) return prev
      const next = [...prev]
      while (next.length < ctrlCount) next.push({ id: uid(), name: `Series ${next.length + 1}` })
      next.length = ctrlCount
      return next
    })
  }, [lanes])

  useEffect(() => {
    const handler = () => setIsMobile(window.innerWidth < 768)
    window.addEventListener('resize', handler)
    return () => window.removeEventListener('resize', handler)
  }, [])

  const dragRef = useRef<DragState | null>(null); dragRef.current = drag
  const imgWRef = useRef(0); imgWRef.current = imgW
  const imgHRef = useRef(0); imgHRef.current = imgH
  const cdWRef = useRef(0)
  const cdHRef = useRef(0)
  const stepRef = useRef<Step>(1); stepRef.current = step
  const stripsRef = useRef<Strip[]>([]); stripsRef.current = strips
  const roiRef = useRef<ROI | null>(null); roiRef.current = roi
  const activeStripIdRef = useRef<string | null>(null); activeStripIdRef.current = activeStripId
  const selectedBandRef = useRef<{ stripId: string; gi: number } | null>(null); selectedBandRef.current = selectedBand
  const selectedBgStripRef = useRef<string | null>(null); selectedBgStripRef.current = selectedBgStrip
  const bgDrawStripRef = useRef<string | null>(null); bgDrawStripRef.current = bgDrawStrip
  const invertSignalRef = useRef(true); invertSignalRef.current = invertSignal
  const bandPaddingRef = useRef(18); bandPaddingRef.current = bandPadding
  const useBgSubtractRef = useRef(false); useBgSubtractRef.current = useBgSubtract
  const lanesRef = useRef<Lane[]>([]); lanesRef.current = lanes
  const rawChannelRRef = useRef<Float32Array | null>(null); rawChannelRRef.current = rawChannelR
  const rawChannelGRef = useRef<Float32Array | null>(null); rawChannelGRef.current = rawChannelG
  const rawChannelBRef = useRef<Float32Array | null>(null); rawChannelBRef.current = rawChannelB
  const rawPixelWRef = useRef(0); rawPixelWRef.current = rawPixelW
  const rawPixelHRef = useRef(0); rawPixelHRef.current = rawPixelH
  const adjustedImgRef = useRef<HTMLCanvasElement | null>(null)
  const stackImagesRef = useRef<StackImage[]>([]); stackImagesRef.current = stackImages

  // Derive the grayscale quantitation array from raw channel data + current channel mode.
  // Changing channelMode gives a new Float32Array reference, triggering quantResults recompute.
  const rawPixels = useMemo<Float32Array | null>(() => {
    if (!rawChannelR || !rawChannelG || !rawChannelB) return null
    if (channelMode === 'r') return rawChannelR
    if (channelMode === 'g') return rawChannelG
    if (channelMode === 'b') return rawChannelB
    const n = rawChannelR.length
    const out = new Float32Array(n)
    if (channelMode === 'lum') {
      for (let i = 0; i < n; i++) out[i] = 0.299 * rawChannelR[i] + 0.587 * rawChannelG[i] + 0.114 * rawChannelB[i]
    } else { // avg
      for (let i = 0; i < n; i++) out[i] = (rawChannelR[i] + rawChannelG[i] + rawChannelB[i]) / 3
    }
    return out
  }, [rawChannelR, rawChannelG, rawChannelB, channelMode])

  // Cap canvas height to ~80% of container so tables below are reachable by scrolling.
  // When the image is tall (portrait), reduce canvasDisplayW to maintain aspect ratio.
  // Histogram: 256-bin count of the R channel in linear 0–255 display space.
  const histData = useMemo((): number[] | null => {
    if (!rawChannelR) return null
    const bins = new Array(256).fill(0)
    for (let i = 0; i < rawChannelR.length; i++) {
      bins[Math.min(255, Math.floor(rawChannelR[i] * 255))]++
    }
    return bins
  }, [rawChannelR])

  // Percentile-based auto levels (0.5–99.5), in 0–255 display space.
  const autoLevels = useMemo(() => {
    if (!rawChannelR) return { lo: 0, hi: 255 }
    const sorted = Float32Array.from(rawChannelR).sort()
    const n = sorted.length
    const lo = Math.round(sorted[Math.max(0, Math.floor(n * 0.005))] * 255)
    const hi = Math.round(sorted[Math.min(n - 1, Math.floor(n * 0.995))] * 255)
    return { lo, hi }
  }, [rawChannelR])

  const canvasDisplayW = useMemo(() => {
    if (!imgW || !imgH) return rawContainerW
    const scaledW = Math.round(rawContainerW * zoomPct / 100)
    // When user explicitly zooms above 100%, allow unrestricted size (canvas scrolls)
    if (zoomPct > 100) return scaledW
    const maxH = Math.round(containerH * 0.80)
    const uncappedH = Math.round(scaledW * imgH / imgW)
    if (uncappedH <= maxH) return scaledW
    return Math.max(200, Math.round(maxH * imgW / imgH))
  }, [rawContainerW, containerH, imgW, imgH, zoomPct])

  const canvasDisplayH = useMemo(() => {
    if (!imgW || !imgH) return 500
    return Math.round(canvasDisplayW * imgH / imgW)
  }, [canvasDisplayW, imgW, imgH])
  cdWRef.current = canvasDisplayW
  cdHRef.current = canvasDisplayH

  useEffect(() => {
    const measure = () => {
      // Use measureRef for width (unaffected by canvas overflow) and containerRef for height
      const w = (measureRef.current ?? containerRef.current)?.clientWidth ?? 0
      const h = containerRef.current?.clientHeight ?? 0
      if (w > 200) setRawContainerW(w - 2)
      if (h > 100) setContainerH(h)
    }
    measure()
    const ro = new ResizeObserver(measure)
    if (measureRef.current) ro.observe(measureRef.current)
    if (containerRef.current) ro.observe(containerRef.current)
    return () => ro.disconnect()
  }, [])

  // Track horizontal scroll of the canvas wrapper so handle positions stay in the viewport
  useEffect(() => {
    const el = canvasScrollWrapRef.current
    if (!el) return
    const onScroll = () => setCanvasScrollLeft(el.scrollLeft)
    el.addEventListener('scroll', onScroll, { passive: true })
    return () => el.removeEventListener('scroll', onScroll)
  }, [imgSrc])  // re-attach whenever imgSrc changes (wrapper mounts/unmounts)

  // Drag-and-drop: capture phase on window fires before any element handler or browser default.
  // handleDropRef always points to the latest handler so the closure is never stale.
  const handleDropRef = useRef<(files: File[]) => void>(() => {})
  // Set to true during loadAnalysis to prevent auto-detection from overwriting loaded band positions
  const skipDetectionRef = useRef(false)
  useEffect(() => {
    const onDragOver = (e: DragEvent) => { e.preventDefault(); e.stopPropagation() }
    const onDrop = (e: DragEvent) => {
      e.preventDefault(); e.stopPropagation()
      const files = Array.from(e.dataTransfer?.files ?? [])
      if (files.length) handleDropRef.current(files)
    }
    window.addEventListener('dragover', onDragOver, { capture: true })
    window.addEventListener('drop', onDrop, { capture: true })
    return () => {
      window.removeEventListener('dragover', onDragOver, { capture: true })
      window.removeEventListener('drop', onDrop, { capture: true })
    }
  }, [])

  useEffect(() => {
    setStrips(prev => prev.map(s => ({
      ...s,
      bandCenters: Array.from({ length: lanes.length }, (_, i) => s.bandCenters[i] ?? null)
    })))
  }, [lanes.length]) // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement)?.tagName
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return
      if (e.key === 'Escape') {
        setBgDrawStrip(null); setSelectedBand(null); setSelectedBgStrip(null); return
      }
      if (!['ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight'].includes(e.key)) return
      e.preventDefault()
      const dist = e.shiftKey ? 5 : 1
      const dx = e.key === 'ArrowLeft' ? -dist : e.key === 'ArrowRight' ? dist : 0
      const dy = e.key === 'ArrowUp' ? -dist : e.key === 'ArrowDown' ? dist : 0

      if (stepRef.current === 1) {
        setRoi(prev => prev ? { ...prev, x: prev.x + dx, y: prev.y + dy } : prev); return
      }
      if (stepRef.current === 2) {
        const id = activeStripIdRef.current; if (!id) return
        setStrips(prev => prev.map(s => s.id === id
          ? { ...s, yCenter: s.yCenter + dy, xOffset: s.xOffset + dx } : s)); return
      }
      if (stepRef.current === 3) {
        const bgSel = selectedBgStripRef.current
        if (bgSel) {
          setStrips(prev => prev.map(s => {
            if (s.id !== bgSel || !s.bgBox) return s
            return { ...s, bgBox: { cx: s.bgBox.cx + dx, cy: s.bgBox.cy + dy } }
          })); return
        }
        const sel = selectedBandRef.current
        if (sel) {
          setStrips(prev => prev.map(s => {
            if (s.id !== sel.stripId) return s
            const centers = [...s.bandCenters]
            const bc = centers[sel.gi]
            if (bc) centers[sel.gi] = { ...bc, cx: bc.cx + dx, cy: bc.cy + dy }
            return { ...s, bandCenters: centers }
          }))
        }
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [])

  // Apply a stack of images as a fresh load — resets all analysis state.
  const freshLoad = (images: StackImage[]) => {
    const normalized = renormalizeForStack(images)
    const first = normalized[0]
    const isFilmScan = first.medianBrightness > 0.5
    setInvertSignal(isFilmScan)
    setInvertDisplay(!isFilmScan)
    loadedImgRef.current = first.loadedImg
    setImgSrc(first.imgSrc)
    setImgFileName(first.fileName)
    setImgW(first.rawPixelW); setImgH(first.rawPixelH)
    setRawChannelR(first.rawChannelR); setRawChannelG(first.rawChannelG); setRawChannelB(first.rawChannelB)
    setRawPixelW(first.rawPixelW); setRawPixelH(first.rawPixelH)
    setBitDepth(first.bitDepth); setIsColorImage(first.isColorImage)
    setRoi(null); setStrips([]); setLanes([]); setStep(1); setRoiWasCropped(false); setPreCropSnapshot(null)
    setBrightness(100); setContrast(100)
    setLevelLo(0); setLevelMid(128); setLevelHi(255)
    setStackImages(normalized)
    setCurrentStackIdx(0)
    setStripSelection(new Map())
  }

  // Core file processing — called by click-upload and native drag-and-drop handler.
  // Always performs a fresh load (resets analysis state).
  const processFile = async (file: File) => {
    setUploadError(null)
    try {
      const images = await buildStackImages(file)
      freshLoad(images)
    } catch (err) {
      console.error('[WB] load error:', err)
      setUploadError(err instanceof Error ? err.message : String(err))
    }
  }

  // Keep handleDropRef current so the native drag-and-drop useEffect (above) never has a stale closure
  handleDropRef.current = async (files: File[]) => {
    setUploadError(null)
    try {
      const allImages: StackImage[] = []
      for (const file of files) {
        allImages.push(...(await buildStackImages(file)))
      }
      if (!allImages.length) return
      if (allImages.length > 1) {
        const refW = allImages[0].rawPixelW, refH = allImages[0].rawPixelH
        const mismatch = allImages.find(si => si.rawPixelW !== refW || si.rawPixelH !== refH)
        if (mismatch) {
          setUploadError(
            `Stack error: all images must have the same dimensions. ` +
            `"${allImages[0].fileName}" is ${refW}×${refH} px but ` +
            `"${mismatch.fileName}" is ${mismatch.rawPixelW}×${mismatch.rawPixelH} px.`
          )
          return
        }
      }
      freshLoad(allImages)
    } catch (err) {
      console.error('[WB] drop error:', err)
      setUploadError(err instanceof Error ? err.message : String(err))
    }
  }

  // Mobile: update the handler ref every render so the native listener never has a stale closure
  mobileUploadHandlerRef.current = async () => {
    const input = mobileFileInputRef.current
    const files = input?.files
    if (!files || !files.length) return
    const file = files[0]
    setUploadError(null)
    try {
      const images = await buildStackImages(file)
      freshLoad(images)
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err)
      setUploadError(msg)
    }
  }

  // Attach native change listener to the always-mounted file input.
  // This fires reliably on iOS Safari regardless of React synthetic event delegation.
  useEffect(() => {
    const input = mobileFileInputRef.current
    if (!input) return
    const handler = () => mobileUploadHandlerRef.current()
    input.addEventListener('change', handler)
    return () => input.removeEventListener('change', handler)
  }, [])

  // Upload handler — supports selecting multiple files at once (loaded as a stack).
  const handleUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    // Convert FileList to Array BEFORE clearing the input — clearing the input
    // mutates the live FileList object in place, so files would become empty otherwise.
    const fileArr = Array.from(e.target.files ?? [])
    // Do NOT reset e.target.value on mobile — iOS Safari invalidates File objects
    // when the input is reset before the file has been read, causing silent failure.
    if (!isMobile) e.target.value = ''
    if (!fileArr.length) return
    setUploadError(null)
    try {
      const allImages: StackImage[] = []
      for (const file of fileArr) {
        allImages.push(...(await buildStackImages(file)))
      }
      if (!allImages.length) return
      // Validate: all images in a multi-file load must have the same dimensions
      if (allImages.length > 1) {
        const refW = allImages[0].rawPixelW, refH = allImages[0].rawPixelH
        const mismatch = allImages.find(si => si.rawPixelW !== refW || si.rawPixelH !== refH)
        if (mismatch) {
          setUploadError(
            `Stack error: all images must have the same dimensions. ` +
            `"${allImages[0].fileName}" is ${refW}×${refH} px but ` +
            `"${mismatch.fileName}" is ${mismatch.rawPixelW}×${mismatch.rawPixelH} px. ` +
            `These do not look like images of the same blot.`
          )
          return
        }
      }
      freshLoad(allImages)
    } catch (err) {
      console.error('[WB] load error:', err)
      const msg = err instanceof Error ? err.message : String(err)
      setUploadError(msg)
    }
  }

  // "Add to stack" handler — appends more images without resetting analysis state.
  const handleAddToStack = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const fileArr = Array.from(e.target.files ?? [])
    e.target.value = ''
    if (!fileArr.length) return
    setUploadError(null)
    try {
      const newImages: StackImage[] = []
      for (const file of fileArr) {
        newImages.push(...(await buildStackImages(file)))
      }
      if (!newImages.length) return
      // Validate dimensions against the existing stack
      const existing = stackImagesRef.current
      if (existing.length > 0) {
        const refW = existing[0].rawPixelW, refH = existing[0].rawPixelH
        const mismatch = newImages.find(si => si.rawPixelW !== refW || si.rawPixelH !== refH)
        if (mismatch) {
          setUploadError(
            `Cannot add to stack: dimensions must match the existing images (${refW}×${refH} px). ` +
            `"${mismatch.fileName}" is ${mismatch.rawPixelW}×${mismatch.rawPixelH} px.`
          )
          return
        }
      }
      const newStartIdx = existing.length
      const normalized = renormalizeForStack([...existing, ...newImages])
      setStackImages(normalized)
      setCurrentStackIdx(newStartIdx)
    } catch (err) {
      setUploadError(err instanceof Error ? err.message : String(err))
    }
  }

  // When the user browses to a different image in the stack, swap all per-image state vars.
  // Uses stackImagesRef (ref) so this effect only needs currentStackIdx as a dep.
  useEffect(() => {
    const si = stackImagesRef.current[currentStackIdx]
    if (!si) return
    skipDetectionRef.current = true
    loadedImgRef.current = si.loadedImg
    setImgSrc(si.imgSrc)
    setImgFileName(si.fileName)
    setImgW(si.rawPixelW); setImgH(si.rawPixelH)
    setRawChannelR(si.rawChannelR); setRawChannelG(si.rawChannelG); setRawChannelB(si.rawChannelB)
    setRawPixelW(si.rawPixelW); setRawPixelH(si.rawPixelH)
    setBitDepth(si.bitDepth); setIsColorImage(si.isColorImage)
    setTimeout(() => { skipDetectionRef.current = false }, 50)
  }, [currentStackIdx]) // eslint-disable-line

  const toCanvas = useCallback((ix: number, iy: number) => ({
    cx: ix / imgW * canvasDisplayW,
    cy: iy / imgH * canvasDisplayH
  }), [imgW, imgH, canvasDisplayW, canvasDisplayH])

  function clientToImg(clientX: number, clientY: number) {
    const r = canvasRef.current!.getBoundingClientRect()
    const iw = imgWRef.current, ih = imgHRef.current
    return {
      ix: Math.max(0, Math.min(iw, (clientX - r.left) / r.width * iw)),
      iy: Math.max(0, Math.min(ih, (clientY - r.top) / r.height * ih))
    }
  }

  function normRect(x0: number, y0: number, x1: number, y1: number): ROI {
    return { x: Math.min(x0, x1), y: Math.min(y0, y1), w: Math.abs(x1 - x0), h: Math.abs(y1 - y0) }
  }

  function cropToROI() {
    if (!roi || !loadedImgRef.current) return
    const rx = Math.round(roi.x), ry = Math.round(roi.y)
    const rw = Math.round(roi.w), rh = Math.round(roi.h)
    if (rw < 4 || rh < 4) return
    // Save pre-crop state so "Back: Redraw ROI" can fully restore the original image
    setPreCropSnapshot({
      imgSrc: imgSrc!, loadedImg: loadedImgRef.current,
      rawChannelR, rawChannelG, rawChannelB,
      rawPixelW, rawPixelH, imgW, imgH,
      stackImages: stackImagesRef.current,
    })

    // Helper: apply the same crop to any StackImage
    const cropSI = (si: StackImage): StackImage => {
      const cc = document.createElement('canvas')
      cc.width = rw; cc.height = rh
      cc.getContext('2d')!.drawImage(si.loadedImg, -rx, -ry)
      const pw = si.rawPixelW
      const newR = new Float32Array(rw * rh)
      const newG = new Float32Array(rw * rh)
      const newB = new Float32Array(rw * rh)
      for (let y = 0; y < rh; y++) {
        for (let x = 0; x < rw; x++) {
          const src = (ry + y) * pw + (rx + x)
          const dst = y * rw + x
          newR[dst] = si.rawChannelR[src] ?? 0
          newG[dst] = si.rawChannelG[src] ?? 0
          newB[dst] = si.rawChannelB[src] ?? 0
        }
      }
      return { ...si, loadedImg: cc, imgSrc: cc.toDataURL(), rawChannelR: newR, rawChannelG: newG, rawChannelB: newB, rawPixelW: rw, rawPixelH: rh }
    }

    const currentSIs = stackImagesRef.current
    if (currentSIs.length > 0) {
      // Stack: crop every image so switching away and back stays consistent
      const cropped = currentSIs.map(cropSI)
      setStackImages(cropped)
      const cur = cropped[currentStackIdx]
      loadedImgRef.current = cur.loadedImg
      setRawChannelR(cur.rawChannelR); setRawChannelG(cur.rawChannelG); setRawChannelB(cur.rawChannelB)
      setImgSrc(cur.imgSrc)
    } else {
      // Single image (loaded from .wba or pre-stack) — original behavior
      const cc = document.createElement('canvas')
      cc.width = rw; cc.height = rh
      cc.getContext('2d')!.drawImage(loadedImgRef.current, -rx, -ry)
      loadedImgRef.current = cc
      if (rawChannelR && rawChannelG && rawChannelB && rawPixelW > 0) {
        const pw = rawPixelW
        const newR = new Float32Array(rw * rh)
        const newG = new Float32Array(rw * rh)
        const newB = new Float32Array(rw * rh)
        for (let y = 0; y < rh; y++) {
          for (let x = 0; x < rw; x++) {
            const src = (ry + y) * pw + (rx + x)
            const dst = y * rw + x
            newR[dst] = rawChannelR[src]
            newG[dst] = rawChannelG[src]
            newB[dst] = rawChannelB[src]
          }
        }
        setRawChannelR(newR); setRawChannelG(newG); setRawChannelB(newB)
      }
      setImgSrc(cc.toDataURL())
    }

    setRawPixelW(rw); setRawPixelH(rh)
    setImgW(rw); setImgH(rh)
    setRoi({ x: 0, y: 0, w: rw, h: rh })
    setRoiWasCropped(true)
  }

  function getBandInfo(strip: Strip, gi: number, r: ROI) {
    const numLanes = lanesRef.current.length || 1
    const effectiveW = r.w - strip.xTrimL - strip.xTrimR
    const laneW = effectiveW / numLanes
    const leftEdge = r.x + strip.xOffset + strip.xTrimL
    const bc = strip.bandCenters[gi]
    return {
      cx: bc ? bc.cx : leftEdge + (gi + 0.5) * laneW,
      cy: bc ? bc.cy : strip.yCenter,
      rotation: bc ? bc.rotation : 0,
      w: strip.boxW, h: strip.boxH,
    }
  }

  // ── Band detection ─────────────────────────────────────────────────────────

  const runDetection = useCallback(() => {
    const img = loadedImgRef.current
    const r = roiRef.current
    const currentStrips = stripsRef.current
    const currentLanes = lanesRef.current
    if (!img || !r || !currentStrips.length || !currentLanes.length) return

    setDetecting(true)
    setTimeout(() => {
      const off = document.createElement('canvas')
      const rR = rawChannelRRef.current, rG = rawChannelGRef.current, rB = rawChannelBRef.current
      const pw = rawPixelWRef.current, ph = rawPixelHRef.current
      off.width = (rR && pw) ? pw : (img instanceof HTMLImageElement ? img.naturalWidth : img.width)
      off.height = (rR && ph) ? ph : (img instanceof HTMLImageElement ? img.naturalHeight : img.height)
      const ctx = off.getContext('2d')!
      if (rR && rG && rB && pw > 0 && ph > 0) {
        // Use raw pixel values (0–1 float) scaled to 0–255.
        // This gives true linear signal with no auto-levels compression,
        // yielding much better band/background contrast for detection.
        const imgData = ctx.createImageData(pw, ph)
        const n = pw * ph
        for (let i = 0; i < n; i++) {
          const v = Math.round(((rR[i] + rG[i] + rB[i]) / 3) * 255)
          imgData.data[i * 4] = v; imgData.data[i * 4 + 1] = v
          imgData.data[i * 4 + 2] = v; imgData.data[i * 4 + 3] = 255
        }
        ctx.putImageData(imgData, 0, 0)
      } else {
        ctx.drawImage(img, 0, 0)
      }

      const numLanes = currentLanes.length

      setStrips(prev => prev.map(strip => {
        const effectiveW = r.w - strip.xTrimL - strip.xTrimR
        const laneW = effectiveW / numLanes
        const leftEdge = r.x + strip.xOffset + strip.xTrimL
        const results: ({ centerY: number; bandH: number; centerX: number; bandW: number } | null)[] = []

        for (let gi = 0; gi < numLanes; gi++) {
          if (!currentLanes[gi]?.active) { results.push(null); continue }
          const srx = leftEdge + gi * laneW
          const sry = strip.yCenter - strip.height / 2
          results.push(detectBandInLane(ctx, srx, sry, laneW, strip.height, invertSignalRef.current))
        }

        const detected = results.filter(Boolean) as { centerY: number; bandH: number; centerX: number; bandW: number }[]
        const heights = detected.map(d => d.bandH)
        const rawH = heights.length > 0 ? heights.reduce((a, b) => a + b, 0) / heights.length : strip.height * 0.3
        const padMult = 1 + (2 * bandPaddingRef.current / 100)
        const proposedH = rawH * padMult
        const widths = detected.map(d => d.bandW)
        const rawW = widths.length > 0
          ? Math.min(laneW, widths.reduce((a, b) => a + b, 0) / widths.length)
          : laneW * 0.85
        const proposedW = Math.min(laneW * 0.95, rawW * padMult)

        const detectedYs = detected.map(d => d.centerY).sort((a, b) => a - b)
        const medianY = detectedYs.length > 0
          ? detectedYs[Math.floor(detectedYs.length / 2)]
          : strip.yCenter

        // Lane x-centers: detected peaks snapped to band positions; missing lanes
        // interpolated between neighbours or extrapolated using strip edges as anchors.
        const sry = strip.yCenter - strip.height / 2
        const rawLaneXCenters = findLaneCenters(ctx, leftEdge, sry, effectiveW, strip.height, numLanes, laneW)
        // Clamp each center so band boxes never exceed the strip's horizontal extent
        const halfBoxW = proposedW / 2
        const laneXCenters = rawLaneXCenters.map(cx =>
          Math.max(leftEdge + halfBoxW, Math.min(leftEdge + effectiveW - halfBoxW, cx))
        )

        const newCenters: (BandCenter | null)[] = strip.bandCenters.map((existing, gi) => {
          if (!currentLanes[gi]?.active) return existing
          const prevRot = existing?.rotation ?? 0
          // Preserve manually-placed positions; only auto-detect for null (new/fresh) entries
          if (existing) return { cx: existing.cx, cy: existing.cy, rotation: prevRot }
          const res = results[gi]
          const cx = laneXCenters[gi]
          if (res) return { cx, cy: res.centerY, rotation: prevRot }
          return { cx, cy: medianY, rotation: prevRot }
        })

        // Position bgBox side by side, horizontally centered in image, vertically centered in ROI
        // Preserve bgBox if already placed; only compute default for new strips
        const bgBox = strip.bgBox ?? null // will be assigned below with index info
        return { ...strip, boxW: proposedW, boxH: proposedH, approved: false, bandCenters: newCenters, bgBox }
      }).map((strip, i, arr) => {
        if (strip.bgBox) return strip
        const n = arr.length
        const gap = 8
        const totalW = arr.reduce((s, st) => s + st.boxW, 0) + (n - 1) * gap
        const xOffset = arr.slice(0, i).reduce((s, st) => s + st.boxW + gap, 0)
        const rawCx = r.x + (r.w - totalW) / 2 + xOffset + strip.boxW / 2
        const cx = Math.max(r.x + strip.boxW / 2, Math.min(r.x + r.w - strip.boxW / 2, rawCx))
        const cy = r.y + r.h / 2
        return { ...strip, bgBox: { cx, cy } }
      }))

      setDetecting(false)
    }, 20)
  }, [])

  useEffect(() => {
    if (skipDetectionRef.current) return
    if (step === 3 && strips.length > 0 && lanes.length > 0) runDetection()
  }, [step]) // eslint-disable-line react-hooks/exhaustive-deps

  // Real-time padding update: scale existing box sizes by the ratio of new to old multiplier.
  const prevBandPaddingRef = useRef(18)
  useEffect(() => {
    const oldMult = 1 + (2 * prevBandPaddingRef.current / 100)
    const newMult = 1 + (2 * bandPadding / 100)
    prevBandPaddingRef.current = bandPadding
    if (oldMult === newMult || strips.length === 0) return
    const ratio = newMult / oldMult
    setStrips(prev => prev.map(s => ({ ...s, boxW: Math.max(2, s.boxW * ratio), boxH: Math.max(2, s.boxH * ratio) })))
  }, [bandPadding]) // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    if (skipDetectionRef.current) return
    if (step === 3 && strips.length > 0) runDetection()
  }, [lanes.length]) // eslint-disable-line react-hooks/exhaustive-deps

  // Reset strip selection when strips change (e.g. new antibody list entered)
  useEffect(() => { setStripSelection(new Map()) }, [strips])

  useEffect(() => {
    if (!useBgSubtract || !roi || strips.length === 0) return
    setStrips(prev => {
      const needsBox = prev.filter(s => !s.bgBox)
      if (needsBox.length === 0) return prev
      const n = prev.length
      const gap = 8
      return prev.map((strip, i) => {
        if (strip.bgBox) return strip
        const boxW = strip.boxW || 40
        const totalW = n * boxW + (n - 1) * gap
        const rawCx = roi.x + (roi.w - totalW) / 2 + boxW / 2 + i * (boxW + gap)
        const cx = Math.max(roi.x + boxW / 2, Math.min(roi.x + roi.w - boxW / 2, rawCx))
        const cy = roi.y + roi.h / 2
        return { ...strip, bgBox: { cx, cy } }
      })
    })
  }, [useBgSubtract]) // eslint-disable-line react-hooks/exhaustive-deps

  const allApproved = strips.length > 0 && strips.every(s => s.approved)

  const sanitizeFilename = (s: string) => s.replace(/[^a-zA-Z0-9_-]/g, '_').replace(/_+/g, '_').replace(/^_|_$/, '')

  const exportStripTIFFs = async (customZipName?: string) => {
    if (!roi) return
    const zip = new JSZip()
    const baseFileName = sanitizeFilename(imgFileName || 'blot')
    const zipName = customZipName ? sanitizeFilename(customZipName) || baseFileName + '_strips' : baseFileName + '_strips'

    for (const strip of strips) {
      // Determine source image: assigned stack image, or current image
      let srcR: Float32Array, srcG: Float32Array, srcB: Float32Array
      let srcW: number, srcH: number, srcIsColor: boolean, srcBitDepth: number

      if (stackImages.length > 1 && stripSelection.has(strip.id)) {
        const si = stackImages.find(s => s.id === stripSelection.get(strip.id))
        if (!si) continue
        srcR = si.rawChannelR; srcG = si.rawChannelG; srcB = si.rawChannelB
        srcW = si.rawPixelW; srcH = si.rawPixelH
        srcIsColor = si.isColorImage; srcBitDepth = si.bitDepth
      } else {
        if (!rawChannelR || !rawChannelG || !rawChannelB) continue
        srcR = rawChannelR; srcG = rawChannelG; srcB = rawChannelB
        srcW = rawPixelW; srcH = rawPixelH
        srcIsColor = isColorImage; srcBitDepth = bitDepth
      }

      // Crop to strip row across full ROI width, in image pixel coordinates
      const x0 = Math.max(0, Math.round(roi.x))
      const y0 = Math.max(0, Math.round(strip.yCenter - strip.height / 2))
      const x1 = Math.min(srcW, Math.round(roi.x + roi.w))
      const y1 = Math.min(srcH, Math.round(strip.yCenter + strip.height / 2))
      const cropW = x1 - x0, cropH = y1 - y0
      if (cropW <= 0 || cropH <= 0) continue

      // Export raw pixel values — identical to the original image within the strip region.
      // rawChannel values are normalized 0–1 from the source bit depth; scale back to 16-bit.
      // For a 16-bit source this recovers the exact original values. For 8-bit sources the
      // values are proportionally scaled into the 16-bit range (visually identical).
      // exportInverted = "ensure output has dark bands on white background"
      // Inversion is only needed when the source has bright bands (invertSignal=false).
      // For dark-band images (invertSignal=true) the raw data is already dark-on-white.
      const shouldInvert = exportInverted && !invertSignal
      const applyInvert = (v: number) => shouldInvert ? 65535 - v : v
      const toU16 = (v: number) => Math.round(v * 65535)

      let tiffBuf: ArrayBuffer
      if (srcIsColor) {
        const px = new Uint16Array(cropW * cropH * 3)
        let i = 0
        for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) {
          const idx = y * srcW + x
          px[i++] = applyInvert(toU16(srcR[idx]))
          px[i++] = applyInvert(toU16(srcG[idx]))
          px[i++] = applyInvert(toU16(srcB[idx]))
        }
        tiffBuf = encodeTIFF(px, cropW, cropH, 3, 16)
      } else {
        const px = new Uint16Array(cropW * cropH)
        let i = 0
        for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++)
          px[i++] = applyInvert(toU16(srcR[y * srcW + x]))
        tiffBuf = encodeTIFF(px, cropW, cropH, 1, 16)
      }

      zip.file(`${baseFileName}_${sanitizeFilename(strip.name)}_strip.tif`, tiffBuf)
    }

    const blob = await zip.generateAsync({ type: 'blob' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url; a.download = `${zipName}.zip`
    document.body.appendChild(a); a.click()
    document.body.removeChild(a); URL.revokeObjectURL(url)
  }

  // ── Pre-render adjusted image (cache) ──────────────────────────────────────
  // Rebuild only when image content or display adjustments change — NOT on every drag.
  // drawCanvas reads from this cache, keeping the hot drag path free of pixel loops.
  // Reads the loadedImg directly from stackImagesRef so it never depends on loadedImgRef
  // being up-to-date (avoids the race where imgSrc didn't change between two TIFFs).
  useEffect(() => {
    const stackSI = stackImagesRef.current[currentStackIdx]
    const img = stackSI ? stackSI.loadedImg : loadedImgRef.current
    if (stackSI) loadedImgRef.current = img  // keep ref in sync
    if (!img || !imgSrc || canvasDisplayW <= 0 || canvasDisplayH <= 0) {
      adjustedImgRef.current = null; return
    }
    const off = document.createElement('canvas')
    off.width = canvasDisplayW; off.height = canvasDisplayH
    const ctx = off.getContext('2d')!
    ctx.drawImage(img, 0, 0, canvasDisplayW, canvasDisplayH)
    const effectiveB = viewOriginal ? 100 : brightness
    const effectiveC = viewOriginal ? 100 : contrast
    const effectiveLo = viewOriginal ? 0 : levelLo
    const effectiveMid = viewOriginal ? 128 : levelMid
    const effectiveHi = viewOriginal ? 255 : levelHi
    const levelsActive = effectiveLo !== 0 || effectiveMid !== 128 || effectiveHi !== 255
    if (invertDisplay || effectiveB !== 100 || effectiveC !== 100 || levelsActive) {
      const imageData = ctx.getImageData(0, 0, canvasDisplayW, canvasDisplayH)
      const d = imageData.data
      const bFactor = effectiveB / 100
      const cFactor = effectiveC / 100
      // Pre-compute levels LUT (0–255 → 0–255)
      const lut = new Uint8Array(256)
      const range = effectiveHi - effectiveLo || 1
      const midNorm = Math.max(0.001, Math.min(0.999, (effectiveMid - effectiveLo) / range))
      const gamma = Math.log(0.5) / Math.log(midNorm)
      for (let v = 0; v < 256; v++) {
        const x = Math.max(0, Math.min(1, (v - effectiveLo) / range))
        lut[v] = Math.max(0, Math.min(255, Math.round(Math.pow(x, gamma) * 255)))
      }
      for (let i = 0; i < d.length; i += 4) {
        let r = lut[d[i]], g = lut[d[i + 1]], b = lut[d[i + 2]]
        if (invertDisplay) { r = 255 - r; g = 255 - g; b = 255 - b }
        r = r * bFactor; g = g * bFactor; b = b * bFactor
        r = (r - 128) * cFactor + 128
        g = (g - 128) * cFactor + 128
        b = (b - 128) * cFactor + 128
        d[i] = Math.max(0, Math.min(255, r)) | 0
        d[i + 1] = Math.max(0, Math.min(255, g)) | 0
        d[i + 2] = Math.max(0, Math.min(255, b)) | 0
      }
      ctx.putImageData(imageData, 0, 0)
    }
    adjustedImgRef.current = off
    setAdjustedImgVersion(v => v + 1)
  }, [imgSrc, currentStackIdx, canvasDisplayW, canvasDisplayH, brightness, contrast, levelLo, levelMid, levelHi, invertDisplay, viewOriginal])

  // ── Draw canvas ────────────────────────────────────────────────────────────

  const drawCanvas = useCallback(() => {
    const canvas = canvasRef.current
    const img = loadedImgRef.current
    if (!canvas || !img || !imgSrc) return
    canvas.width = canvasDisplayW; canvas.height = canvasDisplayH
    const ctx = canvas.getContext('2d')!

    // Blit pre-rendered adjusted image (brightness/contrast/invert pre-applied).
    // Falls back to raw img if cache isn't ready yet.
    ctx.drawImage(adjustedImgRef.current ?? img, 0, 0, canvasDisplayW, canvasDisplayH)

    // Saturation / clipping overlay
    const _satR = rawChannelRRef.current, _satG = rawChannelGRef.current, _satB = rawChannelBRef.current
    const _satPW = rawPixelWRef.current, _satPH = rawPixelHRef.current
    if (showSaturation && _satR && _satG && _satB && _satPW > 0) {
      const satCanvas = document.createElement('canvas')
      satCanvas.width = _satPW; satCanvas.height = _satPH
      const satCtx = satCanvas.getContext('2d')!
      const satData = satCtx.createImageData(_satPW, _satPH)
      const n = _satPW * _satPH
      for (let i = 0; i < n; i++) {
        const r = _satR[i], g = _satG[i], b = _satB[i]
        const base = i * 4
        if (r >= 1.0 || g >= 1.0 || b >= 1.0) {
          satData.data[base] = 255; satData.data[base + 1] = 0; satData.data[base + 2] = 0; satData.data[base + 3] = 210
        } else if (r <= 0.0 && g <= 0.0 && b <= 0.0) {
          satData.data[base] = 0; satData.data[base + 1] = 100; satData.data[base + 2] = 255; satData.data[base + 3] = 180
        }
      }
      satCtx.putImageData(satData, 0, 0)
      ctx.drawImage(satCanvas, 0, 0, canvasDisplayW, canvasDisplayH)
    }

    const roiDraw: ROI | null = drag?.type === 'roi' ? normRect(drag.x0, drag.y0, drag.x1, drag.y1) : roi
    if (roiDraw) {
      const { cx: rx, cy: ry } = toCanvas(roiDraw.x, roiDraw.y)
      const { cx: rw, cy: rh } = toCanvas(roiDraw.w, roiDraw.h)
      ctx.save()
      ctx.strokeStyle = '#facc15'; ctx.lineWidth = 2; ctx.setLineDash([6, 4])
      ctx.strokeRect(rx, ry, rw, rh); ctx.setLineDash([])
      ctx.fillStyle = 'rgba(250,204,21,0.04)'; ctx.fillRect(rx, ry, rw, rh)
      ctx.restore()
      // Draw resize handles at midpoints of each edge (only when ROI is placed, not during redraw)
      if (roi && drag?.type !== 'roi') {
        const mx = rx + rw / 2, my = ry + rh / 2
        const hSz = 5
        ctx.fillStyle = '#facc15'
        ;[[mx, ry], [mx, ry + rh], [rx, my], [rx + rw, my]].forEach(([hx, hy]) => {
          ctx.fillRect(hx - hSz, hy - hSz, hSz * 2, hSz * 2)
        })
      }
    }

    if (roi && strips.length > 0) {
      strips.forEach(strip => {
        const { cx: rx } = toCanvas(roi.x + strip.xOffset + strip.xTrimL, 0)
        const { cx: rw } = toCanvas(roi.w - strip.xTrimL - strip.xTrimR, 0)
        const { cy: top } = toCanvas(0, strip.yCenter - strip.height / 2)
        const { cy: bot } = toCanvas(0, strip.yCenter + strip.height / 2)
        const h = bot - top
        const isActive = strip.id === activeStripId

        ctx.save()
        ctx.fillStyle = strip.color + (isActive ? '22' : '14')
        ctx.fillRect(rx, top, rw, h)
        ctx.strokeStyle = strip.color + (isActive ? 'ff' : 'dd')
        ctx.lineWidth = isActive ? 1.5 : 1
        ctx.setLineDash(isActive ? [] : [4, 4])
        ctx.strokeRect(rx, top, rw, h)
        ctx.setLineDash([])

        if (isActive) {
          const hndW = Math.min(50, rw * 0.25), hndX = rx + rw / 2 - hndW / 2
          const hndH = Math.min(30, h * 0.3), hndY = top + h / 2 - hndH / 2
          ctx.fillStyle = strip.color
          ctx.fillRect(hndX, top - 4, hndW, 7)       // top handle
          ctx.fillRect(hndX, bot - 3, hndW, 7)       // bottom handle
          const scrollL = canvasScrollWrapRef.current?.scrollLeft ?? 0
          const wrapW = canvasScrollWrapRef.current?.clientWidth ?? canvasDisplayW
          const viewL = scrollL
          const viewR = scrollL + wrapW
          ctx.fillRect(Math.max(viewL, rx), hndY, 7, hndH)                        // left handle
          ctx.fillRect(Math.min(viewR, rx + rw) - 7, hndY, 7, hndH)              // right handle
        }

        // Label: small flag tab above the top-left corner of the strip
        ctx.font = `${isActive ? 'bold' : 'normal'} 11px sans-serif`
        const tw = ctx.measureText(strip.name).width
        const flagX = rx + 4, flagH = 18
        ctx.fillStyle = isActive ? strip.color : strip.color + 'bb'
        ctx.fillRect(flagX, top - flagH, tw + 10, flagH)
        ctx.fillStyle = '#fff'
        ctx.fillText(strip.name, flagX + 5, top - flagH / 2 + 4)
        ctx.restore()
      })
    }

    if (roi && strips.length > 0 && step >= 3) {
      const numLanes = lanes.length
      if (numLanes > 0) {
        strips.forEach(strip => {
          for (let gi = 0; gi < numLanes; gi++) {
            if (!lanes[gi]?.active) continue
            const rawInfo = getBandInfo(strip, gi, roi)
            const _bandPrev = bandDragPreviewRef.current
            const info = { ...rawInfo }
            if (_bandPrev) {
              if (_bandPrev.type === 'move' && _bandPrev.stripId === strip.id && _bandPrev.gi === gi) {
                info.cx = _bandPrev.cx; info.cy = _bandPrev.cy
              } else if (_bandPrev.type === 'resize' && _bandPrev.stripId === strip.id) {
                info.w = _bandPrev.boxW; info.h = _bandPrev.boxH
              } else if (_bandPrev.type === 'rotate' && _bandPrev.stripId === strip.id && _bandPrev.gi === gi) {
                info.rotation = _bandPrev.rotation
              }
            }
            const { cx: ccx, cy: ccy } = toCanvas(info.cx, info.cy)
            const { cx: bw, cy: bh } = toCanvas(info.w, info.h)
            const isSel = selectedBand?.stripId === strip.id && selectedBand?.gi === gi

            ctx.save()
            ctx.translate(ccx, ccy)
            ctx.rotate(info.rotation * Math.PI / 180)
            ctx.strokeStyle = strip.color
            ctx.lineWidth = isSel ? 1.5 : 0.75
            ctx.strokeRect(-bw / 2, -bh / 2, bw, bh)
            ctx.fillStyle = strip.color + (isSel ? '28' : '14')
            ctx.fillRect(-bw / 2, -bh / 2, bw, bh)
            ctx.font = 'bold 11px monospace'
            ctx.textAlign = 'center'
            ctx.textBaseline = 'middle'
            ctx.lineWidth = 2.5
            ctx.lineJoin = 'round'
            ctx.strokeStyle = '#000'
            ctx.strokeText(String(gi + 1), 0, 0)
            ctx.fillStyle = '#fff'
            ctx.fillText(String(gi + 1), 0, 0)

            if (isSel) {
              ctx.fillStyle = '#fff'; ctx.strokeStyle = '#333'; ctx.lineWidth = 1
              ctx.fillRect(bw / 2 - 5, bh / 2 - 5, 9, 9)
              ctx.strokeRect(bw / 2 - 5, bh / 2 - 5, 9, 9)
              ctx.beginPath(); ctx.moveTo(0, -bh / 2); ctx.lineTo(0, -bh / 2 - 16)
              ctx.strokeStyle = strip.color; ctx.lineWidth = 1; ctx.stroke()
              ctx.beginPath(); ctx.arc(0, -bh / 2 - 16, 5, 0, Math.PI * 2)
              ctx.fillStyle = strip.color; ctx.fill()
            }
            ctx.restore()
          }
        })
      }
    }

    // Background boxes — only shown when background subtraction is enabled
    if (step >= 3 && useBgSubtract) {
      strips.forEach(strip => {
        const preview = bgBoxPreviewRef.current
        const b = (preview && preview.stripId === strip.id)
          ? { cx: preview.cx, cy: preview.cy }
          : strip.bgBox
        if (!b) return
        const { cx: bx, cy: by } = toCanvas(b.cx, b.cy)
        const { cx: bw, cy: bh } = toCanvas(strip.boxW, strip.boxH)
        const isBgSel = strip.id === selectedBgStrip
        ctx.save()
        ctx.translate(bx, by)
        ctx.strokeStyle = strip.color
        ctx.lineWidth = isBgSel ? 0.75 : 0.5
        ctx.setLineDash(isBgSel ? [] : [4, 3])
        ctx.strokeRect(-bw / 2, -bh / 2, bw, bh)
        ctx.setLineDash([])
        ctx.fillStyle = strip.color + (isBgSel ? '28' : '14')
        ctx.fillRect(-bw / 2, -bh / 2, bw, bh)
        ctx.font = '14px monospace'
        ctx.textAlign = 'center'
        ctx.textBaseline = 'middle'
        ctx.lineWidth = 2.5
        ctx.lineJoin = 'round'
        ctx.strokeStyle = '#000'
        ctx.strokeText('Bg', 0, 0)
        ctx.fillStyle = '#fff'
        ctx.fillText('Bg', 0, 0)
        ctx.restore()
      })
    }
  }, [imgSrc, canvasDisplayW, canvasDisplayH, roi, strips, drag, step, lanes, activeStripId, selectedBand, selectedBgStrip, toCanvas, showSaturation, adjustedImgVersion, useBgSubtract, bgPreviewTick, bandPreviewTick, canvasScrollLeft])

  useEffect(() => { drawCanvas() }, [drawCanvas])

  // ── Hit tests ──────────────────────────────────────────────────────────────

  function hitStripLabel(ix: number, iy: number): string | null {
    const r = roiRef.current
    if (!r || ix >= r.x || ix < r.x - 200) return null
    for (const s of stripsRef.current)
      if (iy >= s.yCenter - s.height / 2 && iy <= s.yCenter + s.height / 2) return s.id
    return null
  }

  function hitRoiHandle(ix: number, iy: number): 'top' | 'bottom' | 'left' | 'right' | null {
    const r = roiRef.current; if (!r) return null
    const hzW = 10 / cdWRef.current * imgWRef.current
    const hzH = 10 / cdHRef.current * imgHRef.current
    const mx = r.x + r.w / 2, my = r.y + r.h / 2
    if (Math.abs(ix - mx) <= hzW && Math.abs(iy - r.y) <= hzH) return 'top'
    if (Math.abs(ix - mx) <= hzW && Math.abs(iy - (r.y + r.h)) <= hzH) return 'bottom'
    if (Math.abs(ix - r.x) <= hzW && Math.abs(iy - my) <= hzH) return 'left'
    if (Math.abs(ix - (r.x + r.w)) <= hzW && Math.abs(iy - my) <= hzH) return 'right'
    return null
  }

  function hitStripPart(ix: number, iy: number): { id: string; part: 'top' | 'bottom' | 'left' | 'right' | 'body' } | null {
    const r = roiRef.current
    if (!r) return null
    const edgeZone = 10 / cdHRef.current * imgHRef.current
    const edgeZoneX = 10 / cdWRef.current * imgWRef.current
    for (const s of stripsRef.current) {
      const top = s.yCenter - s.height / 2, bot = s.yCenter + s.height / 2
      const leftEdge = r.x + s.xOffset + s.xTrimL, rightEdge = r.x + s.xOffset + r.w - s.xTrimR
      if (iy < top - edgeZone || iy > bot + edgeZone) continue
      if (ix < leftEdge - edgeZoneX || ix > rightEdge + edgeZoneX) continue
      if (s.id === activeStripIdRef.current) {
        if (Math.abs(iy - top) <= edgeZone) return { id: s.id, part: 'top' }
        if (Math.abs(iy - bot) <= edgeZone) return { id: s.id, part: 'bottom' }
        if (iy >= top && iy <= bot) {
          if (Math.abs(ix - leftEdge) <= edgeZoneX) return { id: s.id, part: 'left' }
          // Right handle may be clamped to viewport right edge — use clamped position for hit test
          const rightEdgeCanvas = rightEdge / imgWRef.current * cdWRef.current
          const scrollL = canvasScrollWrapRef.current?.scrollLeft ?? 0
          const wrapW = canvasScrollWrapRef.current?.clientWidth ?? cdWRef.current
          const clampedRightCanvas = Math.min(scrollL + wrapW, rightEdgeCanvas)
          const clampedRightImg = clampedRightCanvas / cdWRef.current * imgWRef.current
          if (Math.abs(ix - clampedRightImg) <= edgeZoneX) return { id: s.id, part: 'right' }
        }
      }
      if (iy >= top && iy <= bot) return { id: s.id, part: 'body' }
    }
    return null
  }

  function hitBand(ix: number, iy: number): { stripId: string; gi: number } | null {
    const r = roiRef.current; if (!r) return null
    const numLanes = lanesRef.current.length
    for (const s of stripsRef.current) {
      for (let gi = 0; gi < numLanes; gi++) {
        if (!lanesRef.current[gi]?.active) continue
        const info = getBandInfo(s, gi, r)
        const dx = ix - info.cx, dy = iy - info.cy
        const rad = -info.rotation * Math.PI / 180
        const lx = dx * Math.cos(rad) - dy * Math.sin(rad)
        const ly = dx * Math.sin(rad) + dy * Math.cos(rad)
        if (Math.abs(lx) <= info.w / 2 && Math.abs(ly) <= info.h / 2) return { stripId: s.id, gi }
      }
    }
    return null
  }

  function hitResizeHandle(ix: number, iy: number): boolean {
    const sel = selectedBandRef.current; if (!sel) return false
    const r = roiRef.current; if (!r) return false
    const s = stripsRef.current.find(st => st.id === sel.stripId); if (!s) return false
    const info = getBandInfo(s, sel.gi, r)
    const dx = ix - info.cx, dy = iy - info.cy
    const rad = -info.rotation * Math.PI / 180
    const lx = dx * Math.cos(rad) - dy * Math.sin(rad)
    const ly = dx * Math.sin(rad) + dy * Math.cos(rad)
    const hSzImg = 10 / cdWRef.current * imgWRef.current
    return Math.abs(lx - info.w / 2) <= hSzImg && Math.abs(ly - info.h / 2) <= hSzImg
  }

  function hitRotationHandle(ix: number, iy: number): boolean {
    const sel = selectedBandRef.current; if (!sel) return false
    const r = roiRef.current; if (!r) return false
    const s = stripsRef.current.find(st => st.id === sel.stripId); if (!s) return false
    const info = getBandInfo(s, sel.gi, r)
    const handleDistImg = 16 / cdHRef.current * imgHRef.current
    const rad = info.rotation * Math.PI / 180
    const hWorld = {
      x: info.cx + (info.h / 2 + handleDistImg) * Math.sin(rad),
      y: info.cy - (info.h / 2 + handleDistImg) * Math.cos(rad)
    }
    const hitSz = 8 / cdWRef.current * imgWRef.current
    return Math.hypot(ix - hWorld.x, iy - hWorld.y) <= hitSz
  }

  function hitBgBox(ix: number, iy: number): string | null {
    if (stepRef.current !== 3 || !useBgSubtractRef.current) return null
    for (const s of stripsRef.current) {
      if (!s.bgBox) continue
      const dx = ix - s.bgBox.cx, dy = iy - s.bgBox.cy
      if (Math.abs(dx) <= s.boxW / 2 && Math.abs(dy) <= s.boxH / 2) return s.id
    }
    return null
  }

  // ── Global mouse handlers ──────────────────────────────────────────────────

  useEffect(() => {
    const onMove = (e: MouseEvent) => {
      const d = dragRef.current; if (!d) return
      const { ix, iy } = clientToImg(e.clientX, e.clientY)
      if (d.type === 'roi') {
        setDrag({ ...d, x1: ix, y1: iy })
      } else if (d.type === 'roi-resize') {
        const dx = ix - d.startIX, dy = iy - d.startIY
        const r = d.origRoi
        let newRoi: ROI
        if (d.edge === 'top') {
          const newY = Math.min(r.y + dy, r.y + r.h - 10)
          newRoi = { x: r.x, y: newY, w: r.w, h: r.y + r.h - newY }
        } else if (d.edge === 'bottom') {
          newRoi = { ...r, h: Math.max(10, r.h + dy) }
        } else if (d.edge === 'left') {
          const newX = Math.min(r.x + dx, r.x + r.w - 10)
          newRoi = { x: newX, y: r.y, w: r.x + r.w - newX, h: r.h }
        } else {
          newRoi = { ...r, w: Math.max(10, r.w + dx) }
        }
        setRoi(newRoi)
      } else if (d.type === 'strip-move') {
        const r = roiRef.current
        setStrips(prev => prev.map(s => {
          if (s.id !== d.id) return s
          const rawOffset = d.origXOffset + (ix - d.startIX)
          // Clamp so left and right handles stay within the image bounds
          const minOffset = r ? -r.x - s.xTrimL : rawOffset
          const maxOffset = r ? imgWRef.current - r.x - r.w + s.xTrimR : rawOffset
          return { ...s, yCenter: d.origYCenter + (iy - d.startIY), xOffset: Math.max(minOffset, Math.min(maxOffset, rawOffset)) }
        }))
      } else if (d.type === 'strip-resize') {
        if (d.edge === 'left' || d.edge === 'right') {
          const dx = ix - d.startIX
          setStrips(prev => prev.map(s => {
            if (s.id !== d.id) return s
            const roiW = roiRef.current?.w ?? 0
            if (d.edge === 'left') {
              const newTrimL = Math.max(0, Math.min(roiW - d.origXTrimR - 5, d.origXTrimL + dx))
              return { ...s, xTrimL: newTrimL }
            } else {
              const newTrimR = Math.max(0, Math.min(roiW - d.origXTrimL - 5, d.origXTrimR - dx))
              return { ...s, xTrimR: newTrimR }
            }
          }))
        } else {
          const dy = iy - d.startIY
          setStrips(prev => prev.map(s => {
            if (s.id !== d.id) return s
            if (d.edge === 'top') {
              const newTop = Math.min(d.origTop + dy, d.origBottom - 5)
              return { ...s, yCenter: (newTop + d.origBottom) / 2, height: d.origBottom - newTop }
            } else {
              const newBot = Math.max(d.origBottom + dy, d.origTop + 5)
              return { ...s, yCenter: (d.origTop + newBot) / 2, height: newBot - d.origTop }
            }
          }))
        }
      } else if (d.type === 'band-move') {
        const ddx = ix - d.startIX, ddy = iy - d.startIY
        bandDragPreviewRef.current = { type: 'move', stripId: d.stripId, gi: d.gi, cx: d.origCX + ddx, cy: d.origCY + ddy }
        setBandPreviewTick(t => t + 1)
      } else if (d.type === 'band-resize') {
        const dw = ix - d.startIX, dh = iy - d.startIY
        bandDragPreviewRef.current = { type: 'resize', stripId: d.stripId, boxW: Math.max(4, d.origW + dw), boxH: Math.max(4, d.origH + dh) }
        setBandPreviewTick(t => t + 1)
      } else if (d.type === 'band-rotate') {
        const currentAngle = Math.atan2(iy - d.bcy, ix - d.bcx) * 180 / Math.PI
        const newRot = (d.origRotation + (currentAngle - d.startMouseAngle) + 360) % 360
        bandDragPreviewRef.current = { type: 'rotate', stripId: d.stripId, gi: d.gi, rotation: newRot }
        setBandPreviewTick(t => t + 1)
      } else if (d.type === 'bg-move') {
        const ddx = ix - d.startIX, ddy = iy - d.startIY
        bgBoxPreviewRef.current = { stripId: d.stripId, cx: d.origCX + ddx, cy: d.origCY + ddy }
        setBgPreviewTick(t => t + 1)
      } else if (d.type === 'bg-draw') {
        setDrag({ ...d, x1: ix, y1: iy })
      }
    }

    const onUp = (e: MouseEvent) => {
      const d = dragRef.current; if (!d) return
      if (d.type === 'roi') {
        const { ix, iy } = clientToImg(e.clientX, e.clientY)
        const r = normRect(d.x0, d.y0, ix, iy)
        if (r.w > 10 && r.h > 10) setRoi(r)
      }
      if (d.type === 'bg-move') {
        const preview = bgBoxPreviewRef.current
        if (preview) {
          const { stripId, cx, cy } = preview
          setStrips(prev => prev.map(s => s.id !== stripId ? s : { ...s, bgBox: { cx, cy } }))
          bgBoxPreviewRef.current = null
        }
      }
      if (d.type === 'band-move') {
        const preview = bandDragPreviewRef.current
        if (preview?.type === 'move') {
          const { stripId, gi, cx, cy } = preview
          setStrips(prev => prev.map(s => {
            if (s.id !== stripId) return s
            const centers = [...s.bandCenters]
            const bc = centers[gi]
            centers[gi] = { cx, cy, rotation: bc?.rotation ?? 0 }
            return { ...s, bandCenters: centers }
          }))
          bandDragPreviewRef.current = null
        }
      }
      if (d.type === 'band-resize') {
        const preview = bandDragPreviewRef.current
        if (preview?.type === 'resize') {
          const { stripId, boxW, boxH } = preview
          setStrips(prev => prev.map(s => s.id !== stripId ? s : { ...s, boxW, boxH, approved: false }))
          bandDragPreviewRef.current = null
        }
      }
      if (d.type === 'band-rotate') {
        const preview = bandDragPreviewRef.current
        if (preview?.type === 'rotate') {
          const { stripId, gi, rotation } = preview
          setStrips(prev => prev.map(s => {
            if (s.id !== stripId) return s
            const centers = [...s.bandCenters]
            const bc = centers[gi]
            if (bc) centers[gi] = { ...bc, rotation }
            return { ...s, bandCenters: centers }
          }))
          bandDragPreviewRef.current = null
        }
      }
      setDrag(null)
    }

    window.addEventListener('mousemove', onMove)
    window.addEventListener('mouseup', onUp)
    return () => { window.removeEventListener('mousemove', onMove); window.removeEventListener('mouseup', onUp) }
  }, []) // eslint-disable-line react-hooks/exhaustive-deps

  // ── Mouse down ─────────────────────────────────────────────────────────────

  const onMouseDown = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const { ix, iy } = clientToImg(e.clientX, e.clientY)

    if (bgDrawStripRef.current) {
      setDrag({ type: 'bg-draw', stripId: bgDrawStripRef.current, x0: ix, y0: iy, x1: ix, y1: iy })
      setBgDrawStrip(null); return
    }

    if (stepRef.current === 1) {
      const roiEdge = hitRoiHandle(ix, iy)
      if (roiEdge) {
        setDrag({ type: 'roi-resize', edge: roiEdge, origRoi: roiRef.current!, startIX: ix, startIY: iy })
        return
      }
      setDrag({ type: 'roi', x0: ix, y0: iy, x1: ix, y1: iy }); return
    }

    if (stepRef.current === 2) {
      const labelHit = hitStripLabel(ix, iy)
      if (labelHit) { setActiveStripId(labelHit); return }
      const hit = hitStripPart(ix, iy)
      if (hit) {
        setActiveStripId(hit.id)
        const s = stripsRef.current.find(s => s.id === hit.id)
        if (!s) return
        if (hit.part === 'body')
          setDrag({ type: 'strip-move', id: hit.id, startIX: ix, startIY: iy, origXOffset: s.xOffset, origYCenter: s.yCenter })
        else
          setDrag({ type: 'strip-resize', id: hit.id, edge: hit.part, startIX: ix, startIY: iy, origTop: s.yCenter - s.height / 2, origBottom: s.yCenter + s.height / 2, origXTrimL: s.xTrimL, origXTrimR: s.xTrimR })
      } else { setActiveStripId(null) }
      return
    }

    if (stepRef.current === 3) {
      const bgHit = hitBgBox(ix, iy)
      if (bgHit) {
        setSelectedBgStrip(bgHit); setSelectedBand(null)
        const s = stripsRef.current.find(st => st.id === bgHit)
        if (!s?.bgBox) return
        setDrag({ type: 'bg-move', stripId: bgHit, startIX: ix, startIY: iy, origCX: s.bgBox.cx, origCY: s.bgBox.cy })
        return
      }
      if (hitRotationHandle(ix, iy)) {
        const sel = selectedBandRef.current
        const s = sel ? stripsRef.current.find(st => st.id === sel.stripId) : null
        const bc = sel ? s?.bandCenters[sel.gi] : null
        if (!sel || !s || !bc) return
        setDrag({ type: 'band-rotate', stripId: sel.stripId, gi: sel.gi, bcx: bc.cx, bcy: bc.cy, startMouseAngle: Math.atan2(iy - bc.cy, ix - bc.cx) * 180 / Math.PI, origRotation: bc.rotation })
        return
      }
      if (hitResizeHandle(ix, iy)) {
        const sel = selectedBandRef.current
        const s = sel ? stripsRef.current.find(st => st.id === sel.stripId) : null
        if (!sel || !s) return
        setDrag({ type: 'band-resize', stripId: sel.stripId, startIX: ix, startIY: iy, origW: s.boxW, origH: s.boxH })
        return
      }
      const bHit = hitBand(ix, iy)
      if (bHit) {
        setSelectedBand(bHit); setSelectedBgStrip(null)
        const s = stripsRef.current.find(st => st.id === bHit.stripId)
        const r = roiRef.current
        if (!s || !r) return
        const info = getBandInfo(s, bHit.gi, r)
        setDrag({ type: 'band-move', stripId: bHit.stripId, gi: bHit.gi, startIX: ix, startIY: iy, origCX: info.cx, origCY: info.cy })
      } else {
        setSelectedBand(null); setSelectedBgStrip(null)
      }
    }
  }

  const canvasCursor = step === 1 ? 'crosshair'
    : drag?.type === 'roi-resize' ? (drag.edge === 'top' || drag.edge === 'bottom' ? 'ns-resize' : 'ew-resize')
    : drag?.type === 'strip-resize' ? (drag.edge === 'top' || drag.edge === 'bottom' ? 'ns-resize' : 'ew-resize')
    : drag?.type === 'band-resize' ? 'nwse-resize'
    : drag?.type === 'band-rotate' ? 'crosshair'
    : (drag?.type === 'strip-move' || drag?.type === 'band-move' || drag?.type === 'bg-move') ? 'grabbing'
    : step === 2 ? 'grab' : step === 3 ? 'move' : 'default'

  // ── Generate strips ────────────────────────────────────────────────────────

  const generateStrips = () => {
    if (!roi) return
    const names = antibodyInput.split('\n').map(n => n.trim()).filter(Boolean)
    if (!names.length) return
    const slotH = roi.h / names.length
    const defaultLaneW = lanes.length > 0 ? roi.w / lanes.length : roi.w / 10
    setStrips(names.map((name, i) => ({
      id: uid(), name, color: STRIP_COLORS[i % STRIP_COLORS.length],
      yCenter: roi.y + slotH * (i + 0.5), xOffset: 0, xTrimL: 0, xTrimR: 0,
      height: slotH * 0.65,
      boxW: defaultLaneW * 0.85, boxH: slotH * 0.3,
      approved: false, isNegCtrl: false, isLoadingCtrl: false, bandCenters: Array(lanes.length).fill(null), bgBox: null,
    })))
  }

  // ── Lanes ──────────────────────────────────────────────────────────────────

  const addLane = () => {
    setLanes(prev => {
      const refLabel = prev.length > 0 ? prev[0].label : ''
      const maxOrder = prev.reduce((m, l) => Math.max(m, l.order ?? 0), 0)
      const next = [...prev, { id: uid(), label: refLabel, concentration: null, unit: (prev[0]?.unit ?? 'uM') as ConcentrationUnit, customUnit: prev[0]?.customUnit ?? '', isNormRef: false, normGroup: 1, active: true, order: maxOrder + 1 }]
      return next
    })
  }

  const updateLane = (id: string, patch: Partial<Lane>) => {
    setLanes(prev => {
      const idx = prev.findIndex(l => l.id === id)
      let updated: Lane[]
      if (idx === 0 && 'label' in patch) {
        const oldLabel = prev[0].label
        updated = prev.map((l, i) => {
          if (i === 0) return { ...l, ...patch }
          if (l.label === oldLabel) return { ...l, label: patch.label as string }
          return l
        })
      } else {
        updated = prev.map(l => l.id === id ? { ...l, ...patch } : l)
      }
      // When ctrl assignment changes, auto-recompute normGroup for all non-ctrl lanes
      if ('isNormRef' in patch) {
        const ctrlIdxs: number[] = []
        updated.forEach((l, i) => { if (l.isNormRef && !l.deleted) ctrlIdxs.push(i) })
        updated = updated.map((l, i) => {
          if (l.isNormRef || l.deleted) return l
          const preceding = ctrlIdxs.filter(ci => ci <= i)
          const ctrlPos = preceding.length > 0 ? preceding[preceding.length - 1] : ctrlIdxs[0]
          const groupNum = ctrlPos !== undefined ? ctrlIdxs.indexOf(ctrlPos) + 1 : 1
          return { ...l, normGroup: groupNum }
        })
      }
      return updated
    })
  }

  const removeLane = (id: string) => setLanes(prev => {
    let updated = prev.map(l => l.id === id ? { ...l, deleted: !l.deleted } : l)
    // Re-assign normGroup based on remaining non-deleted control lanes
    const ctrlIdxs: number[] = []
    updated.forEach((l, i) => { if (l.isNormRef && !l.deleted) ctrlIdxs.push(i) })
    updated = updated.map((l, i) => {
      if (l.isNormRef || l.deleted) return l
      const preceding = ctrlIdxs.filter(ci => ci <= i)
      const ctrlPos = preceding.length > 0 ? preceding[preceding.length - 1] : ctrlIdxs[0]
      const groupNum = ctrlPos !== undefined ? ctrlIdxs.indexOf(ctrlPos) + 1 : 1
      return { ...l, normGroup: groupNum }
    })
    return updated
  })

  const [reorderMode, setReorderMode] = useState(false)
  const [pendingOrder, setPendingOrder] = useState<Map<string, number | null>>(new Map())

  const setLaneOrder = (id: string, newOrder: number | null) => {
    setLanes(prev => prev.map(l => {
      if (l.id === id) return { ...l, order: newOrder }
      if (newOrder !== null && l.order === newOrder) return { ...l, order: null }  // displace duplicate
      return l
    }))
  }

  // ── Quantitation ───────────────────────────────────────────────────────────

  const quantResults = useMemo(() => {
    if (!allApproved || !rawPixels) return new Map<string, QuantResult>()
    if (!roi || !strips.length || !lanes.length) return new Map<string, QuantResult>()
    const activeLanesWithIdx = lanes
      .map((l, i) => ({ ...l, idx: i }))
      .filter(l => l.active && !l.deleted)
      .sort((a, b) => {
        if (a.order === null && b.order === null) return 0
        if (a.order === null) return 1
        if (b.order === null) return -1
        return a.order - b.order
      })
    if (!activeLanesWithIdx.length) return new Map<string, QuantResult>()
    const pw = rawPixelW, ph = rawPixelH

    // Pass 1: compute raw totals and bg-subtracted values for every strip.
    const stripData = new Map<string, { bgTotal: number; rawTotals: number[]; bgSub: number[] }>()
    for (const strip of strips) {
      const bgTotal = (useBgSubtract && strip.bgBox)
        ? rotatedBoxTotal(rawPixels, pw, ph, strip.bgBox.cx, strip.bgBox.cy, strip.boxW, strip.boxH, 0, invertSignal)
        : 0
      const rawTotals = activeLanesWithIdx.map(({ idx }) => {
        const info = getBandInfo(strip, idx, roi)
        return rotatedBoxTotal(rawPixels, pw, ph, info.cx, info.cy, info.w, info.h, info.rotation, invertSignal)
      })
      const bgSub = bgTotal > 0 ? rawTotals.map(t => t - bgTotal) : rawTotals
      stripData.set(strip.id, { bgTotal, rawTotals, bgSub })
    }

    // Loading control: one strip can be marked isLoadingCtrl. Its bg-subtracted
    // values divide every other strip's bg-subtracted values lane-by-lane before
    // control-lane normalization. This corrects for unequal loading per lane.
    const lcStrip = strips.find(s => s.isLoadingCtrl)
    const lcBgSub = lcStrip ? (stripData.get(lcStrip.id)?.bgSub ?? null) : null

    // Pass 2: apply loading-ctrl division and control-lane normalization.
    const result = new Map<string, QuantResult>()
    // Build map: ctrl group number (1,2,...) → index in activeLanesSlice
    // Also build reverse map: lane index → its ctrl group number (for ctrl lanes only)
    const ctrlByGroup = new Map<number, number>()   // group num → lane index
    const ctrlGroupOfLane = new Map<number, number>() // lane index → group num (ctrl lanes only)
    let ctrlGroupNum = 0
    activeLanesWithIdx.forEach((l, i) => {
      if (l.isNormRef) {
        ctrlGroupNum++
        ctrlByGroup.set(ctrlGroupNum, i)
        ctrlGroupOfLane.set(i, ctrlGroupNum)
      }
    })
    const hasCtrl = ctrlByGroup.size > 0

    for (const strip of strips) {
      const { bgTotal, rawTotals, bgSub } = stripData.get(strip.id)!

      // Divide by loading ctrl lane-by-lane (skip for the loading ctrl strip itself).
      const adjustedBgSub = (lcBgSub && !strip.isLoadingCtrl)
        ? bgSub.map((v, i) => lcBgSub[i] > 0 ? v / lcBgSub[i] : v)
        : bgSub

      // Normalize each lane to its assigned ctrl group.
      // Ctrl lanes normalize to themselves → 1.0. Non-ctrl lanes use lane.normGroup.
      let normalized: number[]
      if (!hasCtrl) {
        normalized = adjustedBgSub
      } else {
        normalized = adjustedBgSub.map((v, i) => {
          const lane = activeLanesWithIdx[i]
          const group = lane.isNormRef
            ? (ctrlGroupOfLane.get(i) ?? 1)   // ctrl lane: use its own group number
            : (lane.normGroup ?? 1)            // non-ctrl lane: use assigned group
          const refIdx = ctrlByGroup.get(group) ?? ctrlByGroup.get(1)!
          const refVal = adjustedBgSub[refIdx]
          return refVal > 0 ? v / refVal : v
        })
      }

      // bgSubValues always stores raw bg-subtracted intensities (not LC-divided)
      // so the user can inspect the raw numbers in the detailed table.
      result.set(strip.id, { rawTotals, bgTotal, bgSubValues: bgSub, signals: normalized })
    }
    return result
  }, [strips, lanes, roi, rawPixels, rawPixelW, rawPixelH, allApproved, useBgSubtract, invertSignal, channelMode])

  // Per-image quantitation for all stack images. Computed once when all strips are approved.
  const stackQuantResults = useMemo((): Map<string, Map<string, QuantResult>> | null => {
    if (!allApproved || stackImages.length <= 1 || !roi || !strips.length || !lanes.length) return null
    const activeLanesWithIdx = lanes
      .map((l, i) => ({ ...l, idx: i }))
      .filter(l => l.active && !l.deleted)
      .sort((a, b) => {
        if (a.order === null && b.order === null) return 0
        if (a.order === null) return 1
        if (b.order === null) return -1
        return a.order - b.order
      })
    if (!activeLanesWithIdx.length) return null

    const outerResult = new Map<string, Map<string, QuantResult>>()

    for (const si of stackImages) {
      // Compute rawPixels for this image
      const rR = si.rawChannelR, rG = si.rawChannelG, rB = si.rawChannelB
      const n = rR.length
      let rawPix: Float32Array
      if (channelMode === 'r') { rawPix = rR }
      else if (channelMode === 'g') { rawPix = rG }
      else if (channelMode === 'b') { rawPix = rB }
      else {
        rawPix = new Float32Array(n)
        if (channelMode === 'lum') {
          for (let i = 0; i < n; i++) rawPix[i] = 0.299 * rR[i] + 0.587 * rG[i] + 0.114 * rB[i]
        } else {
          for (let i = 0; i < n; i++) rawPix[i] = (rR[i] + rG[i] + rB[i]) / 3
        }
      }
      const pw = si.rawPixelW, ph = si.rawPixelH

      // Two-pass quant (same logic as quantResults above)
      const stripData = new Map<string, { bgTotal: number; rawTotals: number[]; bgSub: number[] }>()
      for (const strip of strips) {
        const bgTotal = (useBgSubtract && strip.bgBox)
          ? rotatedBoxTotal(rawPix, pw, ph, strip.bgBox.cx, strip.bgBox.cy, strip.boxW, strip.boxH, 0, invertSignal)
          : 0
        const rawTotals = activeLanesWithIdx.map(({ idx }) => {
          const info = getBandInfo(strip, idx, roi)
          return rotatedBoxTotal(rawPix, pw, ph, info.cx, info.cy, info.w, info.h, info.rotation, invertSignal)
        })
        const bgSub = bgTotal > 0 ? rawTotals.map(t => t - bgTotal) : rawTotals
        stripData.set(strip.id, { bgTotal, rawTotals, bgSub })
      }

      const lcStrip = strips.find(s => s.isLoadingCtrl)
      const lcBgSub = lcStrip ? (stripData.get(lcStrip.id)?.bgSub ?? null) : null
      const ctrlByGroup = new Map<number, number>()
      const ctrlGroupOfLane = new Map<number, number>()
      let ctrlGroupNum = 0
      activeLanesWithIdx.forEach((l, i) => {
        if (l.isNormRef) { ctrlGroupNum++; ctrlByGroup.set(ctrlGroupNum, i); ctrlGroupOfLane.set(i, ctrlGroupNum) }
      })
      const hasCtrl = ctrlByGroup.size > 0
      const imgResult = new Map<string, QuantResult>()
      for (const strip of strips) {
        const { bgTotal, rawTotals, bgSub } = stripData.get(strip.id)!
        const adjustedBgSub = (lcBgSub && !strip.isLoadingCtrl)
          ? bgSub.map((v, i) => lcBgSub[i] > 0 ? v / lcBgSub[i] : v) : bgSub
        const normalized = !hasCtrl ? adjustedBgSub : adjustedBgSub.map((v, i) => {
          const lane = activeLanesWithIdx[i]
          const group = lane.isNormRef ? (ctrlGroupOfLane.get(i) ?? 1) : (lane.normGroup ?? 1)
          const refIdx = ctrlByGroup.get(group) ?? ctrlByGroup.get(1)!
          const refVal = adjustedBgSub[refIdx]
          return refVal > 0 ? v / refVal : v
        })
        imgResult.set(strip.id, { rawTotals, bgTotal, bgSubValues: bgSub, signals: normalized })
      }
      outerResult.set(si.id, imgResult)
    }
    return outerResult
  }, [allApproved, stackImages, strips, lanes, roi, channelMode, useBgSubtract, invertSignal])

  const activeLanes = lanes
    .filter(l => l.active && !l.deleted)
    .sort((a, b) => {
      if (a.order === null && b.order === null) return 0
      if (a.order === null) return 1
      if (b.order === null) return -1
      return a.order - b.order
    })

  const getAxisSettings = (id: string) => plotAxisSettings.get(id) ?? defaultAxis
  const patchAxisSettings = (id: string, patch: Partial<PlotAxisSettings>) => {
    setPlotAxisSettings(prev => {
      const n = new Map(prev)
      n.set(id, { ...(prev.get(id) ?? defaultAxis), ...patch })
      return n
    })
  }

  // ── Save / Load Analysis (.wba) ─────────────────────────────────────────────

  const saveAnalysis = async (downloadName: string) => {
    if (!imgSrc) return
    let imgDataUrl: string
    if (imgSrc.startsWith('data:')) {
      imgDataUrl = imgSrc
    } else {
      const src = loadedImgRef.current
      if (!src) return
      const off = document.createElement('canvas')
      off.width = imgW; off.height = imgH
      off.getContext('2d')!.drawImage(src, 0, 0)
      imgDataUrl = off.toDataURL('image/png')
    }
    const saveObj = {
      version: 1, imgDataUrl, imgFileName, experimentName, bitDepth, isColorImage,
      rawPixelW, rawPixelH, roi, strips, lanes,
      step, channelMode, invertSignal, invertDisplay, brightness, contrast, levelLo, levelMid, levelHi,
      bandPadding, useBgSubtract, fitType, plotType, showDoseResponse, xAxisLabel, yAxisLabel,
      overlapPlots, overlapStrips, overlapGroups, connectLines, seriesList,
      plotAxisSettings: Object.fromEntries(plotAxisSettings), antibodyInput,
    }
    const blob = new Blob([JSON.stringify(saveObj)], { type: 'application/json' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url; a.download = `${downloadName.trim() || 'analysis'}.wba`; a.click()
    URL.revokeObjectURL(url)
    setSaveModalOpen(false)
  }

  const loadAnalysis = (file: File) => {
    const reader = new FileReader()
    reader.onload = (ev) => {
      try {
        const data = JSON.parse(ev.target!.result as string)
        const img = new Image()
        img.onload = () => { try {
          const w = img.naturalWidth, h = img.naturalHeight
          const off = document.createElement('canvas')
          off.width = w; off.height = h
          const ctx = off.getContext('2d')!
          ctx.drawImage(img, 0, 0)
          const px = ctx.getImageData(0, 0, w, h).data
          const r_ch = new Float32Array(w * h)
          const g_ch = new Float32Array(w * h)
          const b_ch = new Float32Array(w * h)
          for (let i = 0; i < w * h; i++) {
            r_ch[i] = px[i * 4] / 255
            g_ch[i] = px[i * 4 + 1] / 255
            b_ch[i] = px[i * 4 + 2] / 255
          }
          loadedImgRef.current = img
          // Suppress auto-detection effects so loaded band positions are preserved
          skipDetectionRef.current = true
          // Pre-sync prevBandPaddingRef so the padding effect doesn't rescale loaded boxes
          prevBandPaddingRef.current = data.bandPadding ?? 18
          setRawChannelR(r_ch); setRawChannelG(g_ch); setRawChannelB(b_ch)
          setRawPixelW(w); setRawPixelH(h)
          setImgW(w); setImgH(h)
          setImgSrc(data.imgDataUrl)
          setImgFileName(data.imgFileName ?? 'untitled')
          setExperimentName(data.experimentName ?? '')
          setBitDepth(data.bitDepth ?? 8)
          setIsColorImage(data.isColorImage ?? true)
          setChannelMode(data.channelMode ?? 'avg')
          setInvertSignal(data.invertSignal ?? true)
          setInvertDisplay(data.invertDisplay ?? false)
          setBrightness(data.brightness ?? 100)
          setContrast(data.contrast ?? 100)
          setLevelLo(data.levelLo ?? 0)
          setLevelMid(data.levelMid ?? 128)
          setLevelHi(data.levelHi ?? 255)
          setBandPadding(data.bandPadding ?? 18)
          setUseBgSubtract(data.useBgSubtract ?? false)
          setFitType(data.fitType ?? '4pl')
          setPlotType(data.plotType ?? 'scatter')
          setShowDoseResponse(data.showDoseResponse ?? false)
          setXAxisLabel(data.xAxisLabel ?? '')
          setYAxisLabel(data.yAxisLabel ?? '')
          setOverlapPlots(data.overlapPlots ?? false)
          setOverlapStrips(data.overlapStrips ?? [])
          setOverlapGroups(data.overlapGroups ?? true)
          setConnectLines(data.connectLines ?? false)
          setSeriesList(data.seriesList ?? [])
          setPlotAxisSettings(data.plotAxisSettings
            ? new Map(Object.entries(data.plotAxisSettings) as [string, PlotAxisSettings][])
            : new Map())
          setRoi(data.roi ?? null)
          setStrips(data.strips ?? [])
          setLanes(data.lanes ?? [])
          setStep(data.step ?? 1)
          setAntibodyInput(data.antibodyInput ?? '')
          setDrag(null)
          setSelectedBand(null)
          setSelectedBgStrip(null)
          setBgDrawStrip(null)
          setDetecting(false)
          setActiveStripId(null)
          setUploadError(null)
          // Stack not saved in .wba — restore single-image mode
          setStackImages([])
          setCurrentStackIdx(0)
          setStripSelection(new Map())
          // Clear suppression flag after effects have run
          setTimeout(() => { skipDetectionRef.current = false }, 50)
        } catch (err) {
          setUploadError(`Failed to restore image from save file: ${err instanceof Error ? err.message : String(err)}`)
        }}
        img.onerror = () => setUploadError('Failed to restore image from save file')
        img.src = data.imgDataUrl
      } catch (err) {
        setUploadError(`Failed to load .wba file: ${err instanceof Error ? err.message : String(err)}`)
      }
    }
    reader.readAsText(file)
  }

  // ─── Render ────────────────────────────────────────────────────────────────

  return (
    <ExperimentNameContext.Provider value={experimentName}>
    <div style={{ height: '100dvh', background: '#0f172a', color: '#e2e8f0', fontFamily: 'system-ui, sans-serif', display: 'flex', flexDirection: 'column' }}>

      {/* Always-mounted file input — never inside a collapsible section.
          iOS Safari requires the element to be stable in the DOM from tap to change event. */}
      <input
        ref={mobileFileInputRef}
        type="file"
        accept="image/*,.pdf,.tif,.tiff"
        style={{ position: 'absolute', width: 0, height: 0, opacity: 0, pointerEvents: 'none' }}
        tabIndex={-1}
        aria-hidden="true"
      />

      {saveModalOpen && (
        <div onClick={() => setSaveModalOpen(false)} style={{ position: 'fixed', inset: 0, background: 'rgba(0,0,0,0.6)', zIndex: 1000, display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
          <div onClick={e => e.stopPropagation()} style={{ background: '#1e293b', border: '1px solid #334155', borderRadius: 10, padding: '24px 28px', width: isMobile ? '95vw' : 360, color: '#e2e8f0' }}>
            <div style={{ fontSize: 14, fontWeight: 700, marginBottom: 14, color: '#7dd3fc' }}>Save Analysis</div>
            {stackImages.length > 1 && (
              <div style={{ fontSize: 11, color: '#fbbf24', background: '#422006', border: '1px solid #92400e', borderRadius: 6, padding: '7px 10px', marginBottom: 14, lineHeight: 1.5 }}>
                Note: only the currently displayed image will be saved. The other {stackImages.length - 1} image{stackImages.length - 1 !== 1 ? 's' : ''} in the stack and any strip assignments will not be included. Re-add them after loading.
              </div>
            )}
            <div style={{ fontSize: 12, color: '#94a3b8', marginBottom: 8 }}>File name <span style={{ color: '#475569' }}>(without extension)</span></div>
            <div style={{ display: 'flex', alignItems: 'center', gap: 0, marginBottom: 18 }}>
              <input
                autoFocus
                value={saveFileName}
                onChange={e => setSaveFileName(e.target.value)}
                onKeyDown={e => { if (e.key === 'Enter') saveAnalysis(saveFileName); if (e.key === 'Escape') setSaveModalOpen(false) }}
                style={{ flex: 1, background: '#0f172a', border: '1px solid #334155', borderRight: 'none', borderRadius: '6px 0 0 6px', color: '#e2e8f0', fontSize: 13, padding: '7px 10px', outline: 'none' }}
              />
              <span style={{ background: '#0f172a', border: '1px solid #334155', borderLeft: 'none', borderRadius: '0 6px 6px 0', color: '#475569', fontSize: 12, padding: '7px 10px', whiteSpace: 'nowrap' }}>.wba</span>
            </div>
            <div style={{ display: 'flex', gap: 8, justifyContent: 'flex-end' }}>
              <button onClick={() => setSaveModalOpen(false)} style={{ padding: '6px 16px', background: '#1e293b', border: '1px solid #334155', borderRadius: 6, color: '#94a3b8', fontSize: 13, cursor: 'pointer' }}>Cancel</button>
              <button onClick={() => saveAnalysis(saveFileName)} style={{ padding: '6px 16px', background: '#0ea5e9', border: 'none', borderRadius: 6, color: '#fff', fontSize: 13, fontWeight: 600, cursor: 'pointer' }}>Download</button>
            </div>
          </div>
        </div>
      )}

      {showInstructions && (
        <div onClick={() => setShowInstructions(false)} style={{ position: 'fixed', inset: 0, background: 'rgba(0,0,0,0.7)', zIndex: 1000, display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
          <div onClick={e => e.stopPropagation()} className="instructions-body" style={{ background: '#1e293b', border: '1px solid #334155', borderRadius: 10, padding: isMobile ? '16px 18px' : '28px 32px', maxWidth: 680, width: isMobile ? '98vw' : '90%', maxHeight: '90vh', overflowY: 'auto', color: '#e2e8f0', fontSize: 13, lineHeight: 1.7 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', marginBottom: 18 }}>
              <span style={{ fontSize: 16, fontWeight: 700, color: '#38bdf8' }}>DMS Western Blot Analyzer <span style={{ fontWeight: 400, fontSize: 12, color: '#64748b' }}>{APP_VERSION}</span></span>
              <button onClick={() => setShowInstructions(false)} style={{ background: 'none', border: 'none', color: '#64748b', fontSize: 18, cursor: 'pointer', lineHeight: 1 }}>✕</button>
            </div>

            <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
            <div style={{ border: '1px solid #334155', borderRadius: 8, padding: '14px 16px' }}>
            <p style={{ fontWeight: 700, color: '#7dd3fc', marginBottom: 8, marginTop: 0 }}>Introduction</p>
            <p>Quantify band intensities from western blot images and export normalized signal data for downstream analysis. You can analyze <b>multiple antibodies from a single blot image</b> by drawing a Region of Interest (ROI) around all the bands and dividing it into horizontal strips — one per antibody. Each strip is independently detected, background-subtracted (optional), and normalized to a control lane of your choice (optional). Lanes correspond to your sample columns and can be labeled with concentrations, time points, or any value for plotting. A built-in plot panel lets you preview scatter and bar plots, fit dose-response curves, and check your results before exporting to CSV.</p>
            <p>The app also supports more advanced workflows. If the same blot was imaged at <b>multiple exposures</b>, load them as an image stack and assign a different exposure to each antibody strip — the app exports a single curated spreadsheet that pulls each strip's data from the image you designated. If your experiment includes <b>two independent sample groups</b> side by side on the same blot, you can designate a separate control lane for each group and the app normalizes them independently, with the option to plot the groups separately. You can also designate one strip as a <b>loading control</b> to correct for unequal sample loading across lanes. Finally, any strip can be marked as a <b>negative control</b> — it will be quantitated and included in the data table, but excluded from curve fitting and EC50 calculation in the scatter plots.</p>

            </div>
            <div style={{ border: '1px solid #334155', borderRadius: 8, padding: '14px 16px' }}>
            <p style={{ fontWeight: 700, color: '#7dd3fc', marginBottom: 8, marginTop: 0 }}>Supported image formats</p>
            <p style={{ marginTop: 0 }}>PNG, JPG, and TIFF (including 16-bit grayscale). For multi-channel color images, you can select which channel (R/G/B) or a grayscale composite to use for quantitation.</p>

            </div>
            <div style={{ border: '1px solid #334155', borderRadius: 8, padding: '14px 16px' }}>
            <p style={{ fontWeight: 700, color: '#7dd3fc', marginBottom: 8, marginTop: 0 }}>Image stacks — multiple exposures of the same blot</p>
            <p style={{ marginTop: 0 }}>When the same blot is imaged at multiple exposure times — short for bright bands, long for faint ones — you can load all images together as a <b>stack</b> and analyze them in a single session. To load a stack, drag and drop or select multiple files at once. Multi-page TIFFs are automatically split into one image per page. All images in a stack must have the same pixel dimensions.</p>
            <p>Once a stack is loaded, an image browser bar appears above the canvas showing <b>Image N of M</b> with ‹/› buttons to navigate. The ROI, strip definitions, lane assignments, and band boxes are shared across all images — you set them up once on any image and they apply to the whole stack.</p>
            <p>Images in a stack are displayed using a <b>shared brightness scale</b> so relative exposure differences are preserved — a 15-second exposure will look fainter than a 35-second exposure of the same blot.</p>
            <p>In Step 3, a <b>Curated Strip Export</b> section appears. Use the dropdown next to each strip to choose which image to use for that strip's quantitation. This lets you assign the short exposure to strips with bright bands and the long exposure to strips with faint bands. Once at least one strip has been assigned and all strips are approved, an <b>Export Curated CSV</b> button appears. The exported file includes a <b>Source Image</b> column identifying which exposure each measurement came from.</p>
            <p style={{ color: '#94a3b8', fontSize: 12 }}><b>Note:</b> Stack settings are not saved in .wba files. On reload, the stack is cleared and the analysis resumes in single-image mode using the image that was active when you saved.</p>

            </div>
            <div style={{ border: '1px solid #334155', borderRadius: 8, padding: '14px 16px' }}>
            <p style={{ fontWeight: 700, color: '#7dd3fc', marginBottom: 8, marginTop: 0 }}>Step 1 — Load Image &amp; ROI</p>
            <p style={{ marginTop: 0 }}>Before uploading, enter an <b>experiment name</b> in the toolbar at the top — it is automatically prepended to all downloaded filenames and plot titles, keeping multiple analyses organized. The sidebar guides you step by step: a numbered, bordered panel shows a contextual hint telling you what to do next. When you are ready to advance, click the <b>Next</b> button that appears <em>below</em> the panel.</p>
            <p>Drag and drop or click to upload your blot image in the <b>Upload Image</b> panel. Supported formats: PNG, JPG, TIFF (including multi-page), and PDF. To load a stack of multiple exposures, select multiple files at once. Once an image is loaded, the <b>Upload Image</b> panel collapses automatically to save space — click its header arrow to expand it again if you need to add more images. In the <b>Image Adjustments &amp; Analysis</b> panel, use the Brightness and Contrast sliders and the <b>Invert display</b> toggle to improve visibility — these display settings do not affect quantitation. Use <b>A/B compare</b> to compare your adjusted view against the original. Note: Brightness, Contrast, and A/B compare are not available when a stack is loaded — use them on single images only. The <b>Highlight saturated / clipped pixels</b> toggle marks overexposed and zero-value pixels on the canvas — useful for checking image quality before quantitating, and available for stacks. The <b>Dark bands on white background</b> checkbox sets signal polarity for quantitation; the app auto-detects this on upload but you can override it if needed.</p>
            <p>The <b>Levels</b> editor provides finer control over how the image is displayed. It shows a histogram of pixel brightness and three draggable markers — <b>Lo</b>, <b>Mid</b>, and <b>Hi</b> — that remap the input brightness range to full black–white output. Dragging Lo rightward clips the shadows to black; dragging Hi leftward clips the highlights to white; dragging Mid (the gamma handle between them) brightens or darkens midtones non-linearly. An <b>Auto levels</b> button sets Lo and Hi to the 1st and 99th percentile of the image brightness distribution, which is a good starting point for most blots. Like Brightness/Contrast, Levels affects display only and has no effect on quantitation.</p>
            <p>Use the <b>Zoom</b> control below the canvas (–/+ buttons or a numeric input) to scale the canvas view from 10% to 200%. Zooming in makes it easier to inspect and adjust band boxes on dense blots. The zoom affects display only — all coordinates and measurements remain at full resolution.</p>
            <p>Click and drag on the image to define a Region of Interest (ROI) that spans all the lanes and strips you want to analyze. Resize it by dragging any edge. If your original image is very large, use the <b>Crop image to ROI</b> button to permanently trim the image to just the ROI — this is only available before any antibody strips are defined, and is irreversible within the session. When drawing the ROI before cropping, leave a margin of empty blot space around the bands — you will need room outside the strip boundaries to place background subtraction boxes later. If your blot image includes <b>molecular weight marker lanes</b> on the left or right edge, try to crop the ROI so those marker columns are excluded — colored or very bright marker bands can interfere with automatic lane x-position detection in Step 3, causing boxes to shift toward the gel edges. After cropping, the <b>Draw ROI</b> panel collapses automatically so the <b>Next: Antibodies/Proteins</b> button is immediately visible — click the panel header to expand it again if needed.</p>
            <p>At any step, a <b>← Back</b> button appears below the Next button, letting you return to the previous step to adjust the ROI, strips, or lane configuration. Going back to Step 1 clears the strip definitions so you can redraw the ROI freely; going back to Step 2 preserves the strip list but re-enters strip editing mode. Band box positions and lane assignments are preserved when moving between Step 2 and Step 3.</p>

            </div>
            <div style={{ border: '1px solid #334155', borderRadius: 8, padding: '14px 16px' }}>
            <p style={{ fontWeight: 700, color: '#7dd3fc', marginBottom: 8, marginTop: 0 }}>Step 2 — Designate Antibodies/Proteins</p>
            <p style={{ marginTop: 0 }}>In the <b>Antibody/Protein Strips</b> panel, enter one antibody or protein name per line, then click <b>Draw strips</b> to divide the ROI into horizontal strips. The ROI is divided into equal-height strips initially — you will almost always need to resize and reposition them to match the actual band migration positions on your blot.</p>
            <p><b>Tips for setting up strips:</b></p>
            <ul style={{ marginTop: 0, paddingLeft: 20 }}>
              <li>Drag a strip <b>body</b> up or down to reposition it vertically. Drag the <b>top or bottom edge</b> to resize it vertically. Make each strip snug around the expected migration region for that antibody.</li>
              <li>Keep strips <b>tight</b> — the narrower a strip, the less background noise is included in each lane's signal profile. Avoid including empty blot space or bands from adjacent antibodies.</li>
              <li>Leave some <b>empty blot space above or below each strip</b> (between strips or between a strip and the ROI edge). You will need this clear area to place background subtraction boxes once you enable background subtraction in Step 3.</li>
              <li>If two antibodies migrate at nearly the same molecular weight, their strips may overlap vertically — the app detects and measures each strip independently, so overlap is fine as long as the band signal for each antibody is actually in its assigned strip.</li>
              <li>Keep strip boundaries <b>away from molecular weight marker lanes</b> on the left or right edge of the blot. Colored marker bands have very high contrast and can pull the automatic lane x-position detection toward the gel edges, misplacing boxes in the first or last lane. If you cannot exclude the markers via the ROI, make sure your strip's left and right edges sit inside the marker columns.</li>
              <li>Strip <b>colors</b> are assigned automatically in order. The color-coded flag at the top-left of each strip on the canvas identifies the antibody.</li>
            </ul>

            </div>
            <div style={{ border: '1px solid #334155', borderRadius: 8, padding: '14px 16px' }}>
            <p style={{ fontWeight: 700, color: '#7dd3fc', marginBottom: 8, marginTop: 0 }}>Step 3 — Label Lanes &amp; Quantitate</p>
            <p style={{ marginTop: 0 }}><b>Lanes</b> correspond to sample columns. Add lanes and assign each a label and optionally a concentration or time point. To temporarily exclude a lane without permanently deleting it, click its <b>×</b> button — the lane will become faint and be removed from all measurements and plots. Click <b>↩</b> to restore it at any time. Optionally, mark one lane per group as <b>CTRL</b> — the signal in every other lane will be divided by the ctrl lane's signal, yielding a normalized ratio. A ctrl lane always reports a value of 1.0. You can have multiple control groups if you have two independent experiments or time courses side by side on the same blot — designate one ctrl lane per group and each non-ctrl lane is normalized to the nearest ctrl. If no ctrl lane is designated, raw signals are reported without normalization.</p>
            <p>Whenever at least one ctrl lane is designated, a <b>Series names</b> panel appears below the lane list. Each series corresponds to one ctrl group. Give each a meaningful name (e.g., "PLP", "Vehicle", "Treatment A"). For a single ctrl group the name is used as the <b>x-axis label</b> on scatter plots (shown as <em>Name (unit)</em>, e.g., "PLP (uM)"). If multiple ctrl groups are defined, the names appear in the plot legend when you use the <b>Show each series in its own plot</b> option, and also appear as <b>group bracket labels above the relevant columns in bar charts</b> — a thin horizontal line with the series name is drawn above the ctrl lane and its associated treatment lanes in each bar chart. If you leave the series name blank and all lanes in a group share the same lane label, that label is used automatically as the x-axis name.</p>
            <p>Lanes are listed in physical left-to-right order by default. If your samples were run in a non-logical order on the gel (for example, a dose series that does not run low-to-high from left to right), use the <b>Reorder lanes</b> button to assign a custom display order. Each lane gets an editable number input — edit all the numbers freely, then click <b>Done reordering</b> to apply. The lane list, quantitation table, and bar charts will re-sort at that point. Use <b>Reset order</b> to return to physical left-to-right order at any time. To wipe all lanes and start the lane configuration over, use <b>Remove all lanes</b> — this clears every lane, band center, and approval for all strips.</p>
            <p><b>Important:</b> Lane reordering affects the data table and bar charts only. It has no effect on scatter plots. In scatter plots, each point is positioned on the x-axis by its assigned concentration or time value — not by its lane position — so a dose-response curve will always display correctly regardless of the physical order samples were run on the gel. If a lane has no concentration or time value assigned, scatter plot points fall back to being labeled by lane name.</p>
            <p>In the <b>Band Detection &amp; Approval</b> panel, click <b>Re-run autodetection</b> to automatically locate band centers within each strip/lane intersection. Here is how the detection works:</p>
            <ul style={{ marginTop: 0, paddingLeft: 20 }}>
              <li><b>Finding bands vertically:</b> For each lane column, the app computes the mean pixel intensity row by row. It subtracts a rolling local baseline (estimated from the darkest pixels in a sliding window) to remove uneven background, then finds the tallest signal peak. The band height is measured as the vertical extent where the signal stays above 25% of the peak height above baseline — this captures the full band rather than just the bright core.</li>
              <li><b>Finding bands horizontally (width):</b> Once the vertical extent is known, the app averages pixel values horizontally within the band's row range. The band width is the extent where this horizontal profile stays above 25% of its peak above local background — again, to capture the full band width rather than just the center.</li>
              <li><b>Locating lane x-positions:</b> The app scans the full strip height horizontally to find signal peaks corresponding to each lane. This snaps boxes to where bands actually appear on the gel rather than assuming they are evenly spaced. For faint or empty lanes (no detectable signal), the x-position is interpolated from the nearest detected neighbors, or extrapolated from the detected spacing if the blank lane is at an edge.</li>
              <li><b>Box sizing:</b> All boxes within a strip are sized to the <b>average</b> of the detected band extents across all lanes. A padding margin (default 18%) is then added on all sides. Adjust the <b>Box padding %</b> slider to grow or shrink all boxes in real time without re-running detection.</li>
            </ul>
            <p style={{ color: '#fbbf24', fontWeight: 600 }}>Automatic detection is a starting point, not a final result. The app will often mis-size or mis-position boxes — especially for faint bands, overlapping bands, or blots with uneven background. Always inspect and manually adjust each box before approving a strip. Do not skip this step.</p>
            <p>To interact with boxes: click to select, drag to move, drag a corner handle to resize, drag the circle handle to rotate. Arrow keys nudge the selected box. All boxes within a strip share the same size — resizing one resizes all for that strip.</p>
            <p>Each strip has two optional designations in the <b>Band Detection &amp; Approval</b> panel — both are optional and can be left unchecked:</p>
            <ul style={{ marginTop: 0, paddingLeft: 20 }}>
              <li><b>Loading ctrl</b> (optional) — mark this strip as a loading control (e.g., total protein, actin, GAPDH). Its per-lane intensities will divide every other strip's intensities lane-by-lane before normalization to the ctrl lane, correcting for unequal sample loading. Only one strip can be the loading control at a time.</li>
              <li><b>Neg ctrl</b> (optional) — marks this strip as a negative control. It is still quantitated normally and appears in the data table, but in scatter plots it is shown as a dotted line with no curve fit or EC50 calculated.</li>
            </ul>
            <p>Once you are satisfied with all box placements for a strip, click <b>Approve</b>. Quantitation tables and plots become available once all strips are approved. At that point the step hint will remind you to consider enabling <b>background subtraction</b> — see the Background Subtraction section below for details.</p>

            </div>
            <div style={{ border: '1px solid #334155', borderRadius: 8, padding: '14px 16px' }}>
            <p style={{ fontWeight: 700, color: '#7dd3fc', marginBottom: 8, marginTop: 0 }}>Background Subtraction</p>
            <p style={{ marginTop: 0 }}>Background subtraction removes local background signal from each band measurement, improving quantitation accuracy on blots with uneven illumination, membrane autofluorescence, or residual chemiluminescent glow. It is optional — skip it if your blot has a clean, uniform background or if you are doing a quick estimate.</p>
            <p><b>How it works:</b> Each strip gets one background (Bg) box. The app measures the average pixel intensity inside the Bg box and subtracts that value from each band's raw total signal before normalization. The same Bg value is applied to every lane in the strip — the background is treated as spatially uniform across lanes. The result is shown in the data table as <b>After background sub</b>.</p>
            <p><b>How to enable it:</b></p>
            <ol style={{ marginTop: 0, paddingLeft: 20 }}>
              <li>Expand the <b>Background Subtraction</b> panel in the left sidebar.</li>
              <li>Check <b>Subtract background</b>. A Bg box will appear on the canvas for each strip.</li>
              <li>Drag each Bg box to a signal-free region of the blot. The box size matches the band boxes for that strip and cannot be changed independently.</li>
              <li>Once positioned, approve each strip as usual in the <b>Band Detection &amp; Approval</b> panel.</li>
            </ol>
            <p><b>Where to place the Bg box:</b></p>
            <ul style={{ marginTop: 0, paddingLeft: 20 }}>
              <li>Place the box in a region with <b>no protein bands</b> — ideally at the same horizontal level as the bands (same membrane area, no lane bias) but vertically offset so there is no signal from the protein of interest.</li>
              <li>The space <b>between strips</b> is usually the best location — it is on the same blot area as the lanes, reflects the local background level, and contains no specific signal.</li>
              <li>When you enable background subtraction, the app places all Bg boxes <b>side by side, horizontally centered in the image</b>, as a convenient starting point. They will rarely be in the right place — always drag each one to an appropriate signal-free region before approving.</li>
              <li>Avoid placing the Bg box over lane edges, the membrane border, bubbles, dust, or any artifact that would make the background estimate unrepresentative.</li>
              <li>The Bg box measures a <b>single representative background value</b> for the whole strip. If your blot has spatially varying background across lanes, consider whether a single-box approach is appropriate, or whether you should adjust the strip boundaries to minimize background variation before quantitating.</li>
            </ul>
            <p style={{ color: '#94a3b8', fontSize: 12 }}><b>Note:</b> Background subtraction can occasionally produce negative values in lanes with very faint or absent bands if the local background is higher than the band signal. These will appear as small negative numbers in the data table — this is expected behavior and indicates that the signal in those lanes is indistinguishable from background.</p>

            </div>
            <div style={{ border: '1px solid #334155', borderRadius: 8, padding: '14px 16px' }}>
            <p style={{ fontWeight: 700, color: '#7dd3fc', marginBottom: 8, marginTop: 0 }}>Viewing plots and exporting data</p>
            <p style={{ marginTop: 0 }}>Switch to the <b>Plot Preview</b> panel on the right. Choose between <b>Scatter</b> (normalized signal vs. concentration/time) and <b>Bar</b> (signal per lane). In Scatter mode, additional options appear: <b>Connect points with lines</b> draws lines between data points; <b>Dose-response curves (semilog + EC50)</b> fits a curve to each strip and annotates the EC50 — this requires numeric concentration values on each lane and at least one non-zero concentration. The ctrl lane at 0 concentration is included as an anchor point for the fit, so a typical setup of one ctrl at 0 + three or more dose lanes will produce a well-defined curve. Use <b>Overlap plots?</b> to overlay multiple antibody strips on a single combined plot. If two or more ctrl lanes are defined, a <b>Show each series in its own plot</b> option appears — this splits each series into its own plot per antibody.</p>
            <p>Two global axis label fields sit below the plot options: <b>X label</b> and <b>Y label</b>. Leave them blank to let the app auto-derive labels (ligand name from lane labels + unit for X; "Signal / Control" for Y). Type a custom label to override the auto-derived value across all scatter plots at once. These fields are saved and restored with the .wba file.</p>
            <p>Each plot has <b>Axis overrides</b> inputs below it (Y min/max/ticks and X min/max/ticks). Leave them blank to let the app scale axes automatically. Enter a value to fix that axis limit or tick count — useful when you want consistent axis ranges across multiple antibody plots for comparison. Changes take effect immediately without re-running detection.</p>
            <p>Export individual plots using the buttons below each plot. <b>Export PNG</b> exports a raster image — use the scale selector (1× – 4×, default 3×) to control resolution; 3× gives a high-resolution image suitable for most uses. <b>Export SVG</b> exports a fully editable vector file that opens in Adobe Illustrator, Affinity Designer, or Inkscape — all lines, markers, axes, and text are individually selectable objects. The SVG also uses the same scale selector to set the coordinate space size. Both formats ask you to confirm a filename before downloading.</p>
            <p>Below the plots, two quantitation tables are available: a full detailed table (raw totals, background-subtracted values, and final normalized signal per lane) and a simplified normalized-signal table. Each table has a <b>lane number row</b> at the top of its header (1, 2, 3, …) above the lane label row, so you can always identify a column by its physical lane position. Column headers remain visible as you scroll down, and the antibody/strip name column remains visible as you scroll right — both are fixed (sticky) regardless of how wide or tall the table is. Each table has two export buttons:</p>
            <ul style={{ marginTop: 0, paddingLeft: 20 }}>
              <li><b>Export Wide CSV</b> — a standard spreadsheet table with one row per antibody (or per antibody × metric in the detailed table). Column headers are the lane label combined with the concentration and unit (e.g. <em>FBP 0 uM</em>, <em>FBP 1 uM</em>, …), or just the label if no concentration is set, or <em>Lane N</em> as a fallback. This format is easy to read and edit in Excel.</li>
              <li><b>Export Tidy CSV</b> — a long-format table with one row per antibody × lane observation. Each piece of metadata (lane number, label, concentration, unit) is a separate column, and the measured value is in the final column. This format is preferred for downstream analysis in Python, R, or AI-assisted data processing, since every row is self-describing and column names are fixed regardless of the number of lanes.</li>
            </ul>
            <p>If you are working with an image stack and have assigned source images to strips via the <b>Curated Strip Export</b> panel, a third pair of <b>Export Wide CSV</b> / <b>Export Tidy CSV</b> buttons appears in that section. The exported files include a <b>Source Image</b> column identifying which exposure each strip's measurement came from. When clicking any Export button, you will be prompted to confirm the filename before downloading — the format (Wide or Tidy) is appended to the filename automatically (e.g. <em>image_quantitated_bands_wide.csv</em>).</p>
            <p style={{ color: '#94a3b8' }}><b>Note:</b> The plots in this app are for data preview only. They are intended to help you verify your quantitation and explore your results — not to produce figures for publication. For publication-quality figures, export your data as CSV and re-plot in GraphPad Prism, Python, R, or your preferred tool.</p>

            </div>
            <div style={{ border: '1px solid #334155', borderRadius: 8, padding: '14px 16px' }}>
            <p style={{ fontWeight: 700, color: '#7dd3fc', marginBottom: 8, marginTop: 0 }}>Export Strip TIFFs</p>
            <p style={{ marginTop: 0 }}>The <b>Data tables &amp; strip exports</b> section (scroll down past the plots) includes an <b>Export Strip TIFFs</b> panel. This exports one cropped TIFF per antibody strip — each TIFF contains only the rows of the original image corresponding to that strip, at full ROI width, in 16-bit grayscale. The pixel values are taken directly from the raw source image with no display adjustments applied, so the TIFFs faithfully represent the original data regardless of any brightness, contrast, or levels settings you have applied in the app.</p>
            <p>If your blot image has <b>bright bands on a dark background</b> (e.g. from a fluorescence imager or a chemiluminescence camera), check <b>Export inverted (dark bands on white background)</b> before downloading. This flips the pixel values so the exported TIFFs look like traditional film western blots — dark bands on a white membrane — which is the conventional format for figures. If your image already has dark bands on a white background (e.g. a scanned film), leave this box unchecked; the TIFF will export exactly as captured. All strips are exported together in a single ZIP archive.</p>

            </div>
            <div style={{ border: '1px solid #334155', borderRadius: 8, padding: '14px 16px' }}>
            <p style={{ fontWeight: 700, color: '#7dd3fc', marginBottom: 8, marginTop: 0 }}>Saving and loading analyses</p>
            <p style={{ marginTop: 0 }}>Use the <b>💾 Save</b> button in the header to save your entire analysis — image, ROI, strips, lanes, band positions, and all settings — to a single <b>.wba</b> file. You will be prompted to choose a filename before the file downloads. To resume later, click <b>📂 Load</b> and select the .wba file; everything will be restored exactly as you left it, including manually adjusted band box positions, background box positions, and series names.</p>
            <p style={{ color: '#94a3b8', marginTop: 0, fontSize: 12 }}><b>Note:</b> For 16-bit TIFF images, the save file stores the display-scaled (8-bit) version of the image. Quantitation results on reload will be computed from 8-bit pixel values rather than the original 16-bit data, which is an acceptable trade-off in most cases. If you need full 16-bit precision, keep the original TIFF and reload it from disk.</p>

            </div>
            <div style={{ border: '1px solid #334155', borderRadius: 8, padding: '14px 16px' }}>
            <p style={{ fontWeight: 700, color: '#7dd3fc', marginBottom: 8, marginTop: 0 }}>Tips</p>
            <ul style={{ marginTop: 0, paddingLeft: 20 }}>
              <li>The app auto-detects image polarity on upload. Images from a chemiluminescence imager (dark background, bright bands) will have <b>Invert display</b> automatically turned on, showing the image as dark bands on a white background for easier viewing — uncheck it if you want to see the original captured image. If your quantitated values look wrong or inverted (e.g. strong-looking bands producing low numbers), toggle the <b>Dark bands on white background</b> checkbox in <b>Image Adjustments &amp; Analysis</b> to override the auto-detection.</li>
              <li>Concentration/time units set on the first lane propagate to all lanes automatically. You can override the unit on any individual lane afterward.</li>
              <li>When you have two independent experiments side by side, designate a ctrl lane for each group. A <b>Show each series in its own plot</b> toggle will appear in the Plot Preview panel, letting you split each group into its own plot.</li>
              <li><b>Strip placement matters for detection quality.</b> If a strip is too tall (contains empty background above and below the actual band row), the detection algorithm may find a weaker signal peak or mis-estimate the baseline. Size each strip to fit snugly around the expected band height.</li>
              <li><b>Band boxes are shared per strip</b> — all boxes in a strip have the same width and height, determined by averaging the detected extents across all lanes. If one lane has a particularly wide or narrow band, it will pull the average. After detection, use the <b>W</b> and <b>H</b> inputs in the Band Detection panel to set a specific size, or drag a corner handle on any individual box (all boxes in the strip resize together).</li>
              <li><b>If autodetection places boxes in the wrong lanes</b> (e.g., shifted left or right), the most common cause is that some lanes contain very faint or absent bands and the x-position detection defaulted to interpolation. Click and drag any mis-placed box to the correct position.</li>
              <li><b>Blank or empty lanes</b> (e.g. a no-treatment control that ran no protein, or an accidentally skipped well) are handled gracefully — the app interpolates their x-position from the nearest detected neighbors and places a band box there anyway. However, these interpolated positions may be slightly off, and the measured signal will be pure background noise. Always inspect boxes in blank lanes after detection. If a lane is truly empty and you do not want it in your quantitation or plots, click its ●/○ toggle in the lane list to deactivate it — it will be excluded from all measurements, tables, and plots while remaining in the lane list for reference.</li>
              <li><b>Strip height is the single biggest factor in detection quality.</b> The detection algorithm measures pixel intensity row-by-row across the full strip height, subtracts a rolling baseline, and looks for the tallest peak. If the strip is too tall — encompassing empty blot space above and below the actual band migration zone — background noise rows dilute the signal profile and the peak becomes harder to distinguish from baseline. Make each strip snug: the top and bottom edges should sit just outside the expected band extent for that antibody across all lanes. A strip that is 20–30% taller than the band itself is ideal; anything more than twice the band height will begin to degrade detection reliability.</li>
              <li><b>Dose-response curves require concentration values.</b> The <b>Dose-response curves</b> option in the Plot Preview panel will have no effect unless each lane has a numeric concentration or time value entered. Once concentrations are set, the x-axis switches from "Lane" to the concentration unit and the curve fit and EC50 annotation appear automatically.</li>
            </ul>

            </div>
            <div style={{ border: '1px solid #334155', borderRadius: 8, padding: '14px 16px' }}>
            <p style={{ fontWeight: 700, color: '#7dd3fc', marginBottom: 8, marginTop: 0 }}>Version History</p>
            <div style={{ borderLeft: '2px solid #334155', paddingLeft: 16 }}>
              <p style={{ margin: '0 0 4px 0', fontWeight: 600, color: '#e2e8f0' }}>v1.3 <span style={{ fontWeight: 400, color: '#64748b', fontSize: 12 }}>— June 2026</span></p>
              <ul style={{ marginTop: 4, marginBottom: 12, paddingLeft: 20, color: '#94a3b8', fontSize: 12 }}>
                <li>Back navigation: ← Back button at each step to return to the previous step without losing work</li>
                <li>Draw ROI panel now opens automatically when an image is loaded, and collapses after cropping</li>
                <li>Series names now appear as group bracket labels above bar chart columns</li>
                <li>Background subtraction boxes now placed side by side, horizontally centered in the image, as a starting point</li>
                <li>Inactive strip outlines are now more visible on the canvas</li>
                <li>Bug fix: background boxes with many strips no longer placed outside the visible image area</li>
              </ul>
              <p style={{ margin: '0 0 4px 0', fontWeight: 600, color: '#e2e8f0' }}>v1.2 <span style={{ fontWeight: 400, color: '#64748b', fontSize: 12 }}>— April 2026</span></p>
              <ul style={{ marginTop: 4, marginBottom: 12, paddingLeft: 20, color: '#94a3b8', fontSize: 12 }}>
                <li>Step-by-step guided sidebar: each step has a numbered bordered panel with a contextual hint</li>
                <li>Experiment name field in toolbar — prepended to all filenames and plot titles</li>
                <li>"Next" buttons now appear below each step's panel for clearer navigation</li>
                <li>Step 2 renamed to "Designate Antibodies/Proteins" for broader applicability</li>
                <li>Soft-delete lanes: × button deactivates a lane without removing it; ↩ restores it</li>
                <li>Bug fix: deleting a control lane now correctly updates normalization group assignments on remaining lanes</li>
                <li>Save/load: manually adjusted band box positions, background box positions, and series names are now fully preserved on reload</li>
                <li>Dose-response EC50 fix: ctrl lane at 0 concentration is now included as an anchor point in the curve fit, enabling EC50 calculation with a typical ctrl + three dose lanes setup</li>
                <li>X-axis label auto-derived from lane labels when all lanes share one name (e.g., all labeled "PLP" → x-axis shows "PLP (uM)"); set a series name to override</li>
                <li>Custom X label and Y label fields in the plot panel — override auto-derived axis labels across all scatter plots</li>
                <li>Performance: dragging band and background boxes no longer triggers full re-quantitation during the drag; positions commit on mouse release</li>
              </ul>
              <p style={{ margin: '0 0 4px 0', fontWeight: 600, color: '#e2e8f0' }}>v1.1 <span style={{ fontWeight: 400, color: '#64748b', fontSize: 12 }}>— March 2026</span></p>
              <ul style={{ marginTop: 4, marginBottom: 12, paddingLeft: 20, color: '#94a3b8', fontSize: 12 }}>
                <li>SVG export for all plots — fully editable in Illustrator, Affinity Designer, and Inkscape</li>
                <li>PNG export scale selector (1× – 4×, default 3×) for high-resolution output</li>
                <li>Fixed combined plot when multiple ctrl groups (series) are defined — groups now plotted as separate traces per antibody</li>
                <li>Export Strip TIFFs — 16-bit cropped TIFF per antibody strip with optional invert</li>
                <li>Improved automatic lane placement: boxes clamped within strip bounds; noise pre-filtered before peak selection</li>
                <li>CSV export redesigned: two buttons per table (Export Wide CSV / Export Tidy CSV); Wide format uses label + concentration as column headers; Tidy format outputs one row per antibody × lane with all metadata as separate columns</li>
                <li>Expanded instructions: Levels editor, zoom control, axis overrides, SVG export, strip TIFFs, blank lane handling, CSV formats</li>
                <li>Various robustness and code quality improvements</li>
              </ul>
              <p style={{ margin: '0 0 4px 0', fontWeight: 600, color: '#e2e8f0' }}>v1.0 <span style={{ fontWeight: 400, color: '#64748b', fontSize: 12 }}>— March 2026</span></p>
              <ul style={{ marginTop: 4, marginBottom: 0, paddingLeft: 20, color: '#94a3b8', fontSize: 12 }}>
                <li>Initial public release</li>
                <li>Multi-strip quantitation from a single blot image</li>
                <li>Automatic band detection with manual adjustment</li>
                <li>Background subtraction, loading control normalization</li>
                <li>Dose-response curve fitting and EC50 calculation</li>
                <li>Image stack support for multi-exposure blots</li>
                <li>Save / load analysis as .wba file</li>
                <li>CSV export of quantitation data</li>
              </ul>
            </div>

            </div>
            </div>

            <div style={{ textAlign: 'right', marginTop: 20 }}>
              <button onClick={() => setShowInstructions(false)} style={{ padding: '6px 20px', background: '#0ea5e9', color: '#fff', border: 'none', borderRadius: 6, cursor: 'pointer', fontSize: 13, fontWeight: 600 }}>Close</button>
            </div>
          </div>
        </div>
      )}

      {isMobile ? (
        /* ── Mobile header ── */
        <div style={{ borderBottom: '1px solid #1e293b', padding: '8px 12px', display: 'flex', flexDirection: 'column', gap: 6 }}>
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
            <span style={{ fontSize: 13, fontWeight: 700, color: '#38bdf8' }}>WB Analyzer <span style={{ fontWeight: 400, fontSize: 11, color: '#64748b' }}>{APP_VERSION}</span></span>
            <div style={{ display: 'flex', gap: 6, alignItems: 'center' }}>
              <button onClick={() => setShowInstructions(true)} style={{ padding: '4px 10px', borderRadius: 14, border: '1px solid #334155', cursor: 'pointer', fontSize: 11, background: '#0f172a', color: '#94a3b8' }}>Help</button>
              <button
                onClick={() => { setSaveFileName(experimentName ? `${experimentName}_band_analyses` : `${imgFileName}_analysis`); setSaveModalOpen(true) }}
                disabled={!imgSrc}
                style={{ padding: '4px 10px', borderRadius: 14, border: '1px solid #334155', cursor: imgSrc ? 'pointer' : 'default', fontSize: 11, background: '#0f172a', color: imgSrc ? '#94a3b8' : '#475569', opacity: imgSrc ? 1 : 0.4 }}>
                Save
              </button>
              <label style={{ padding: '4px 10px', borderRadius: 14, border: '1px solid #334155', cursor: 'pointer', fontSize: 11, background: '#0f172a', color: '#94a3b8', display: 'inline-flex', alignItems: 'center', userSelect: 'none' }}>
                Load
                <input type="file" accept=".wba" style={{ display: 'none' }} onChange={e => { const f = e.target.files?.[0]; if (f) { loadAnalysis(f); e.target.value = '' } }} />
              </label>
            </div>
          </div>
          <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            <input
              value={experimentName}
              onChange={e => setExperimentName(e.target.value)}
              placeholder="Experiment name (e.g. Exp-Yas007)"
              className="experiment-name-input"
              style={{ flex: 1, fontSize: 12, padding: '4px 10px', borderRadius: 14, border: experimentName ? '1px solid #334155' : '1px solid #0e7490', background: experimentName ? '#0f172a' : '#0c1a24', color: '#e2e8f0', outline: 'none' }}
            />
          </div>
          <div style={{ display: 'flex', gap: 4 }}>
            {([1, 2, 3] as Step[]).map(n => (
              <button key={n} onClick={() => { setStep(n); setMobileTab('sidebar') }} style={{
                flex: 1, padding: '4px 2px', borderRadius: 6, border: 'none', cursor: 'pointer', fontSize: 10, fontWeight: 600,
                background: step === n ? '#0ea5e9' : '#1e293b',
                color: step === n ? '#fff' : '#64748b',
              }}>
                {n === 1 ? '1 · Load' : n === 2 ? '2 · Strips' : '3 · Lanes'}
              </button>
            ))}
          </div>
        </div>
      ) : (
        /* ── Desktop header ── */
        <div style={{ padding: '8px 20px 8px', borderBottom: '1px solid #1e293b', display: 'flex', alignItems: 'flex-end', gap: 16 }}>
          <span style={{ fontSize: 17, fontWeight: 700, color: '#38bdf8', flexShrink: 0, paddingBottom: 2 }}>DMS Western Blot Analyzer <span style={{ fontWeight: 400, fontSize: 13, color: '#64748b' }}>{APP_VERSION}</span></span>
          <div style={{ position: 'relative', paddingTop: 16, flexShrink: 0 }}>
            <span style={{ position: 'absolute', top: 0, left: 4, fontSize: 9, fontWeight: 600, color: '#7dd3fc', textTransform: 'uppercase', letterSpacing: '0.06em', whiteSpace: 'nowrap' }}>Experiment name/number</span>
            <input
              value={experimentName}
              onChange={e => setExperimentName(e.target.value)}
              placeholder="e.g. Exp-Yas007"
              title="Experiment name/number — added to plot titles and downloaded file names"
              className="experiment-name-input"
              style={{ fontSize: 12, padding: '3px 10px', borderRadius: 14, border: experimentName ? '1px solid #334155' : '1px solid #0e7490', background: experimentName ? '#0f172a' : '#0c1a24', color: '#e2e8f0', width: 190, outline: 'none' }}
            />
          </div>
          <div style={{ display: 'flex', gap: 6, alignItems: 'center' }}>
            <button onClick={() => setShowInstructions(true)} style={{
              padding: '4px 14px', borderRadius: 20, border: '1px solid #334155', cursor: 'pointer', fontSize: 12, fontWeight: 600,
              background: '#0f172a', color: '#94a3b8',
            }}>Instructions</button>
            {([1, 2, 3] as Step[]).map(n => (
              <button key={n} onClick={() => setStep(n)} style={{
                padding: '4px 14px', borderRadius: 20, border: 'none', cursor: 'pointer', fontSize: 12, fontWeight: 600,
                background: step === n ? '#0ea5e9' : '#1e293b',
                color: step === n ? '#fff' : '#64748b',
                outline: step === n ? '2px solid #38bdf8' : 'none', outlineOffset: 1
              }}>
                {n === 1 ? '1 · Load Image & ROI' : n === 2 ? '2 · Designate Antibodies/Proteins' : '3 · Label Lanes & Quantitate'}
              </button>
            ))}
            <button
              onClick={() => { setSaveFileName(experimentName ? `${experimentName}_band_analyses` : `${imgFileName}_analysis`); setSaveModalOpen(true) }}
              disabled={!imgSrc}
              title="Save analysis to .wba file"
              style={{
                padding: '4px 14px', borderRadius: 20, border: '1px solid #334155',
                cursor: imgSrc ? 'pointer' : 'default', fontSize: 12, fontWeight: 600,
                background: '#0f172a', color: imgSrc ? '#94a3b8' : '#475569',
                opacity: imgSrc ? 1 : 0.4, marginLeft: 6,
              }}>
              💾 Save
            </button>
            <label
              title="Load a saved .wba analysis"
              style={{
                padding: '4px 14px', borderRadius: 20, border: '1px solid #334155',
                cursor: 'pointer', fontSize: 12, fontWeight: 600,
                background: '#0f172a', color: '#94a3b8',
                display: 'inline-flex', alignItems: 'center', userSelect: 'none',
              }}>
              📂 Load
              <input
                type="file" accept=".wba" style={{ display: 'none' }}
                onChange={e => { const f = e.target.files?.[0]; if (f) { loadAnalysis(f); e.target.value = '' } }}
              />
            </label>
          </div>
        </div>
      )}

      <div style={{ display: 'flex', flex: 1, overflow: 'hidden', minHeight: 0 }}>

        {/* Sidebar */}
        <div style={{ width: isMobile ? '100%' : 265, flexShrink: 0, borderRight: isMobile ? 'none' : '1px solid #1e293b', padding: 14, paddingBottom: isMobile ? 60 : 14, overflowY: 'auto', display: isMobile && mobileTab !== 'sidebar' ? 'none' : 'flex', flexDirection: 'column', gap: 12 }}>

          {/* Persistent stack indicator — visible across all steps */}
          {stackImages.length > 1 && (
            <div style={{ padding: '8px 10px', background: '#0c2240', border: '1px solid #0ea5e9', borderRadius: 6 }}>
              <div style={{ fontSize: 12, fontWeight: 700, color: '#38bdf8' }}>
                Stack: {stackImages.length} images loaded
              </div>
              <div style={{ fontSize: 10, color: '#7dd3fc', marginTop: 2 }}>
                {imgW}×{imgH} px · use ‹ › above the image to browse
              </div>
            </div>
          )}

          {step === 1 && (
            <div style={{ border: '1px solid #334155', borderRadius: 10, padding: 10, display: 'flex', flexDirection: 'column', gap: 10 }}>
              <StepGuide step={step} imgSrc={imgSrc} roi={roi} strips={strips} lanes={lanes} allApproved={allApproved} />
              <SideSection title="Upload Image" collapsible forceCollapsed={!!imgSrc}>
                {isMobile ? (
                  /* Mobile: button triggers the always-mounted ref input via .click().
                     This is the only approach that works reliably on iOS Safari —
                     the input element must be stable in the DOM from tap to change event. */
                  <button
                    onClick={() => mobileFileInputRef.current?.click()}
                    style={{ display: 'block', width: '100%', padding: '14px 10px', border: '2px dashed #475569', borderRadius: 8, textAlign: 'center', color: '#94a3b8', fontSize: 14, background: 'transparent', cursor: 'pointer' }}>
                    Tap to select image
                  </button>
                ) : (
                  <label style={{ display: 'block', cursor: 'pointer', padding: 10, border: '2px dashed #475569', borderRadius: 8, textAlign: 'center', color: '#94a3b8', fontSize: 13 }}>
                    Click or drag · PNG / JPG / TIFF / PDF
                    <div style={{ fontSize: 10, color: '#64748b', marginTop: 3 }}>Select multiple files at once to load as a stack</div>
                    <input type="file" multiple accept=".tif,.tiff,.png,.jpg,.jpeg,.pdf,image/*" style={{ display: 'none' }} onChange={handleUpload} />
                  </label>
                )}
                {uploadError && <div style={{ fontSize: 11, color: '#f87171', marginTop: 5, wordBreak: 'break-word' }}>{uploadError}</div>}
                {imgSrc && <div style={{ fontSize: 11, color: '#22d3ee', marginTop: 5 }}>{imgW}×{imgH} px</div>}
                {/* Add more images to an existing stack — desktop only */}
                {imgSrc && !isMobile && (
                  <div style={{ marginTop: 8 }}>
                    <label style={{ display: 'block', cursor: 'pointer' }}>
                      <div style={{ ...btnSmall, width: '100%', textAlign: 'center', fontSize: 11 }}>+ Add image(s) to stack</div>
                      <input type="file" multiple accept=".tif,.tiff,.png,.jpg,.jpeg,.pdf,image/*" style={{ display: 'none' }} onChange={handleAddToStack} />
                    </label>
                    <div style={{ fontSize: 10, color: '#475569', marginTop: 3, lineHeight: 1.4 }}>
                      Adds to the current image without resetting ROI or strips.
                    </div>
                  </div>
                )}
              </SideSection>
              {imgSrc && (
                <SideSection title="Draw ROI" collapsible forceCollapsed={roiWasCropped}>
                  <p style={{ fontSize: 10, color: '#94a3b8', lineHeight: 1.5, marginBottom: 6 }}>
                    Draw a rectangle that encloses all the bands you want to analyze — top to bottom across all antibody strips, and left to right across all lanes. You will divide this region into individual strips (one per antibody) in the next step. Once placed, drag the handles at the midpoint of each edge to resize the ROI, or use the arrow keys to nudge it. If your original image is large, you can crop it to the ROI to make the canvas easier to work with.
                  </p>
                  {roi ? (<>
                    <div style={{ fontSize: 11, color: '#22d3ee', marginBottom: 8 }}>ROI: {Math.round(roi.w)} × {Math.round(roi.h)} px</div>
                    <button onClick={() => { setRoi(null); setRoiWasCropped(false) }} style={{ ...btnSmall, marginBottom: 6, width: '100%' }}>Redraw ROI</button>
                    {strips.length === 0 && (
                      <div style={{ marginBottom: 6 }}>
                        <button onClick={cropToROI} style={{ ...btnSmall, width: '100%', background: '#431407', color: '#fb923c', border: '1px solid #7c2d12' }}>
                          Crop image to ROI
                        </button>
                        <div style={{ fontSize: 10, color: '#64748b', marginTop: 3, lineHeight: 1.4 }}>
                          Irreversible — reload image to undo
                        </div>
                      </div>
                    )}
                  </>) : <div style={{ fontSize: 11, color: '#64748b', fontStyle: 'italic' }}>No ROI drawn yet</div>}
                </SideSection>
              )}
            </div>
          )}
          {step === 1 && roi && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
              <button onClick={() => setStep(2)} style={{ ...btnPrimary, width: '100%' }}>Next: Antibodies/Proteins →</button>
              <button onClick={() => {
                if (preCropSnapshot) {
                  loadedImgRef.current = preCropSnapshot.loadedImg
                  setImgSrc(preCropSnapshot.imgSrc)
                  setRawChannelR(preCropSnapshot.rawChannelR)
                  setRawChannelG(preCropSnapshot.rawChannelG)
                  setRawChannelB(preCropSnapshot.rawChannelB)
                  setRawPixelW(preCropSnapshot.rawPixelW); setRawPixelH(preCropSnapshot.rawPixelH)
                  setImgW(preCropSnapshot.imgW); setImgH(preCropSnapshot.imgH)
                  if (preCropSnapshot.stackImages.length > 0) setStackImages(preCropSnapshot.stackImages)
                  setPreCropSnapshot(null)
                }
                setRoi(null); setRoiWasCropped(false); setStrips([])
              }} style={{ ...btnSmall, width: '100%', padding: '6px 12px' }}>← Back: Redraw ROI</button>
            </div>
          )}

          {imgSrc && (
            <div style={{ order: -1 }}>
            <SideSection title="Image Adjustments & Analysis" collapsible defaultCollapsed optional>
              {/* ── Quantitation settings ── */}
              <div style={{ fontSize: 11, color: '#475569', fontWeight: 600, marginBottom: 6, textTransform: 'uppercase', letterSpacing: '0.05em' }}>Signal &amp; quantitation</div>
              <div style={{ fontSize: 11, marginBottom: 10, padding: '6px 8px', borderRadius: 5, background: '#0f172a', color: invertSignal ? '#86efac' : '#fbbf24', lineHeight: 1.5 }}>
                {invertSignal
                  ? '✓ Detected: dark bands on white background'
                  : '✓ Detected: bright bands on dark background · display auto-inverted'}
              </div>
              <div style={{ marginBottom: 4 }}>
                <label style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: 12, cursor: 'pointer' }}>
                  <input type="checkbox" checked={invertSignal} onChange={e => setInvertSignal(e.target.checked)} />
                  <span>Dark bands on white background</span>
                </label>
                <div style={{ fontSize: 10, marginTop: 3, color: '#64748b', paddingLeft: 20, lineHeight: 1.4 }}>
                  Toggle this if you think the detection above is wrong. It is for quantitation only and does not affect display.
                </div>
              </div>
              <div style={{ marginBottom: 12 }}>
                <div style={{ fontSize: 11, color: '#94a3b8', marginBottom: 4 }}>Channel</div>
                <select
                  value={channelMode}
                  onChange={e => setChannelMode(e.target.value as ChannelMode)}
                  style={{ ...inputStyle, width: '100%' }}>
                  <option value="avg">Average (R+G+B)/3</option>
                  <option value="lum">Luminosity (0.3R+0.6G+0.1B)</option>
                  <option value="r">Red channel only</option>
                  <option value="g">Green channel only</option>
                  <option value="b">Blue channel only</option>
                </select>
                {!isColorImage && <div style={{ fontSize: 11, color: '#64748b', marginTop: 3 }}>Grayscale — all channels identical</div>}
              </div>

              {/* ── Display-only adjustments ── */}
              <div style={{ borderTop: '1px solid #1e293b', paddingTop: 10 }}>
                <div style={{ fontSize: 11, color: '#475569', fontWeight: 600, marginBottom: 6, textTransform: 'uppercase', letterSpacing: '0.05em' }}>Display only</div>
                <div style={{ fontSize: 11, color: '#64748b', marginBottom: 8 }}>
                  {bitDepth}-bit · does not affect quantitation
                </div>
                <label style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: 12, cursor: 'pointer', marginBottom: 10 }}>
                  <input type="checkbox" checked={invertDisplay} onChange={e => setInvertDisplay(e.target.checked)} />
                  <span>Invert display</span>
                </label>
                <>
                  {/* Levels */}
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 4 }}>
                    <span style={{ fontSize: 11, fontWeight: 600, color: '#94a3b8' }}>Levels</span>
                    <div style={{ display: 'flex', gap: 4 }}>
                      <button onClick={() => { setLevelLo(autoLevels.lo); setLevelMid(Math.round((autoLevels.lo + autoLevels.hi) / 2)); setLevelHi(autoLevels.hi) }}
                        style={{ ...btnSmall, fontSize: 10, padding: '1px 7px' }}>Auto</button>
                      <button onClick={() => { setLevelLo(0); setLevelMid(128); setLevelHi(255) }}
                        style={{ ...btnSmall, fontSize: 10, padding: '1px 7px' }}>Reset</button>
                    </div>
                  </div>
                  <LevelsEditor histData={histData} lo={levelLo} mid={levelMid} hi={levelHi}
                    onChange={(lo, mid, hi) => { setLevelLo(lo); setLevelMid(mid); setLevelHi(hi) }} />
                  <div style={{ display: 'flex', gap: 6, marginTop: 4, marginBottom: 10 }}>
                    {([
                      ['Lo', levelLo, (v: number) => { const lo = Math.min(v, levelHi - 2); setLevelLo(lo); setLevelMid(Math.round(lo + (levelHi - lo) / 2)) }],
                      ['Mid', levelMid, (v: number) => setLevelMid(Math.max(levelLo + 1, Math.min(levelHi - 1, v)))],
                      ['Hi', levelHi, (v: number) => { const hi = Math.max(v, levelLo + 2); setLevelHi(hi); setLevelMid(Math.round(levelLo + (hi - levelLo) / 2)) }],
                    ] as [string, number, (v: number) => void][]).map(([label, val, setter]) => (
                      <div key={label} style={{ flex: 1, textAlign: 'center' }}>
                        <div style={{ fontSize: 10, color: '#64748b', marginBottom: 2 }}>{label}</div>
                        <input type="number" min={0} max={255} value={val}
                          onChange={e => setter(Math.max(0, Math.min(255, Number(e.target.value))))}
                          style={{ ...inputStyle, width: '100%', fontSize: 11, padding: '2px 4px', textAlign: 'center' }} />
                      </div>
                    ))}
                  </div>
                  <Slider label="Brightness" value={brightness} min={20} max={300} onChange={setBrightness} />
                  <Slider label="Contrast" value={contrast} min={20} max={300} onChange={setContrast} />
                  <div style={{ display: 'flex', gap: 4, marginTop: 6 }}>
                    <button
                      onClick={() => setViewOriginal(v => !v)}
                      style={{ ...btnSmall, flex: 1, background: viewOriginal ? '#0ea5e9' : undefined, color: viewOriginal ? '#fff' : undefined }}>
                      {viewOriginal ? 'A/B: off' : 'A/B compare'}
                    </button>
                    <button onClick={() => { setBrightness(100); setContrast(100); setLevelLo(0); setLevelMid(128); setLevelHi(255); setViewOriginal(false) }}
                      style={{ ...btnSmall, flex: 1 }}>Reset all</button>
                  </div>
                  <div style={{ fontSize: 10, color: '#475569', marginTop: 4 }}>
                    Drag histogram handles or type values. A/B compares all display edits against the raw image.
                  </div>
                </>
                <div style={{ borderTop: '1px solid #1e293b', marginTop: 10, paddingTop: 10 }}>
                  <label style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: 12, cursor: 'pointer' }}>
                    <input type="checkbox" checked={showSaturation} onChange={e => setShowSaturation(e.target.checked)} />
                    <span>Highlight saturated / clipped pixels</span>
                  </label>
                  {showSaturation && (
                    <div style={{ fontSize: 10, color: '#94a3b8', marginTop: 5, lineHeight: 1.5, paddingLeft: 20 }}>
                      <span style={{ color: '#f87171', fontWeight: 600 }}>■ Red</span> = saturated (max value — signal unreliable)<br />
                      <span style={{ color: '#60a5fa', fontWeight: 600 }}>■ Blue</span> = clipped (zero value)
                    </div>
                  )}
                </div>
              </div>
            </SideSection>
            </div>
          )}

          {step === 2 && (
            <div style={{ border: '1px solid #334155', borderRadius: 10, padding: 10, display: 'flex', flexDirection: 'column', gap: 10 }}>
              <StepGuide step={step} imgSrc={imgSrc} roi={roi} strips={strips} lanes={lanes} allApproved={allApproved} />
              <SideSection title="Antibody/Protein Strips">
                <p style={{ fontSize: 12, color: '#94a3b8', lineHeight: 1.5, marginBottom: 8 }}>List antibodies/proteins top-to-bottom, one per line.</p>
                <textarea value={antibodyInput} onChange={e => setAntibodyInput(e.target.value)}
                  placeholder={"RAPTOR\nmTOR\nRagA\nSestrin2"} rows={7}
                  className="antibody-input"
                  style={{ ...inputStyle, resize: 'vertical', width: '100%' }} />
                <button onClick={generateStrips} style={{ ...btnPrimary, width: '100%', marginTop: 8 }}>Draw strips</button>
                {strips.length > 0 && (<>
                  <p style={{ fontSize: 12, color: '#94a3b8', marginTop: 10, lineHeight: 1.5 }}>
                    Click label to select. Drag or arrow keys to position. Drag handles to resize.
                  </p>
                  {strips.map(s => (
                    <div key={s.id} style={{ display: 'flex', alignItems: 'center', gap: 6, marginTop: 4, cursor: 'pointer', opacity: activeStripId === s.id ? 1 : 0.7 }}
                      onClick={() => setActiveStripId(s.id)}>
                      <div style={{ width: 10, height: 10, borderRadius: 2, background: s.color, flexShrink: 0 }} />
                      <span style={{ fontSize: 12, fontWeight: activeStripId === s.id ? 700 : 400 }}>{s.name}</span>
                    </div>
                  ))}
                </>)}
              </SideSection>
            </div>
          )}
          {step === 2 && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
              {strips.length > 0 && (
                <button onClick={() => setStep(3)} style={{ ...btnPrimary, width: '100%' }}>Next: Lanes →</button>
              )}
              <button onClick={() => { setStep(1); setStrips([]) }} style={{ ...btnSmall, width: '100%', padding: '6px 12px' }}>← Back: Image / ROI</button>
            </div>
          )}
          {step === 3 && (
            <button onClick={() => setStep(2)} style={{ ...btnSmall, width: '100%', padding: '6px 12px' }}>← Back: Antibodies / Proteins</button>
          )}

          {step === 3 && (
            <div style={{ border: '1px solid #334155', borderRadius: 10, padding: 10, display: 'flex', flexDirection: 'column', gap: 10 }}>
              <StepGuide step={step} imgSrc={imgSrc} roi={roi} strips={strips} lanes={lanes} allApproved={allApproved} />
            <SideSection title="Lanes" collapsible>
              <div style={{ display: 'flex', gap: 6, alignItems: 'center', marginBottom: 6 }}>
                <button onClick={addLane} style={{ ...btnSmall, flex: 1 }}>+ Add lane</button>
                <input type="number" min={1} max={50} defaultValue={1} id="add-n-lanes-input"
                  style={{ ...inputStyle, width: 44, fontSize: 11, padding: '2px 4px' }}
                  onKeyDown={e => { if (e.key === 'Enter') { const n = Math.max(1, Math.min(50, Number((e.target as HTMLInputElement).value))); for (let i = 0; i < n; i++) addLane(); (e.target as HTMLInputElement).value = '1' } }} />
                <button onClick={() => {
                  const inp = document.getElementById('add-n-lanes-input') as HTMLInputElement
                  const n = Math.max(1, Math.min(50, Number(inp?.value ?? 1)))
                  for (let i = 0; i < n; i++) addLane()
                  if (inp) inp.value = '1'
                }} style={{ ...btnSmall }}>Add N</button>
              </div>
              {lanes.length > 0 && (
                <button
                  onClick={() => {
                    setLanes([])
                    setStrips(prev => prev.map(s => ({ ...s, bandCenters: [], approved: false })))
                    setSelectedBand(null)
                    setReorderMode(false)
                    setPendingOrder(new Map())
                  }}
                  style={{ ...btnSmall, width: '100%', marginBottom: 6, background: '#3f1010', color: '#fca5a5', border: '1px solid #7f1d1d' }}>
                  Remove all lanes
                </button>
              )}
              <div style={{ marginBottom: 8, display: 'flex', gap: 6 }}>
                <button
                  onClick={() => {
                    if (!reorderMode) {
                      setPendingOrder(new Map(lanes.map(l => [l.id, l.order])))
                      setReorderMode(true)
                    } else {
                      setLanes(prev => prev.map(l => ({ ...l, order: pendingOrder.get(l.id) ?? l.order })))
                      setReorderMode(false)
                    }
                  }}
                  style={{ ...btnSmall, flex: 1, background: reorderMode ? '#1e3a5f' : undefined, color: reorderMode ? '#7dd3fc' : undefined, border: reorderMode ? '1px solid #0ea5e9' : 'none' }}>
                  {reorderMode ? 'Done reordering' : 'Reorder lanes'}
                </button>
                <button
                  onClick={() => {
                    if (reorderMode) {
                      setPendingOrder(new Map(lanes.map((l, i) => [l.id, i + 1])))
                    } else {
                      setLanes(prev => prev.map((l, i) => ({ ...l, order: i + 1 })))
                    }
                  }}
                  style={{ ...btnSmall }}>
                  Reset order
                </button>
              </div>
              {reorderMode && <div style={{ fontSize: 10, color: '#64748b', marginBottom: 8, lineHeight: 1.4 }}>Edit the numbers to set display order. Changes apply when you click Done reordering.</div>}
              {(() => {
                const ctrlLanes = lanes.filter(l => l.isNormRef && !l.deleted)
                const sortedLanes = reorderMode
                  ? [...lanes]
                  : [...lanes].sort((a, b) => {
                      if (a.order === null && b.order === null) return 0
                      if (a.order === null) return 1
                      if (b.order === null) return -1
                      return a.order - b.order
                    })
                return sortedLanes.map((lane, li) => {
                const ctrlNum = lane.isNormRef ? ctrlLanes.findIndex(l => l.id === lane.id) + 1 : 0
                return (
                  <div key={lane.id} style={{ marginBottom: 8, opacity: lane.deleted ? 0.15 : (lane.active ? 1 : 0.4), pointerEvents: lane.deleted ? 'none' : 'auto', position: 'relative' }}>
                    <div style={{ display: 'flex', alignItems: 'center', gap: 4, marginBottom: 3, minWidth: 0 }}>
                      {reorderMode
                        ? <input
                            type="number" min={1}
                            value={pendingOrder.get(lane.id) ?? ''}
                            onChange={e => {
                              const v = e.target.value === '' ? null : Math.max(1, parseInt(e.target.value, 10))
                              if (v === null || !isNaN(v)) setPendingOrder(prev => new Map(prev).set(lane.id, v))
                            }}
                            style={{ ...inputStyle, width: 42, fontSize: 11, padding: '2px 4px', flexShrink: 0, textAlign: 'center', color: pendingOrder.get(lane.id) == null ? '#f87171' : '#7dd3fc' }} />
                        : <span style={{ fontSize: 11, color: '#64748b', width: 22, textAlign: 'right', flexShrink: 0 }}>{lane.order ?? '—'}</span>
                      }
                      <input value={lane.label} onChange={e => updateLane(lane.id, { label: e.target.value })}
                        placeholder="label" style={{ ...inputStyle, flex: 1, minWidth: 0 }} />
                      <button
                        onClick={() => updateLane(lane.id, { isNormRef: !lane.isNormRef })}
                        title={lane.isNormRef ? 'Remove control designation' : 'Mark as control lane'}
                        style={{
                          flexShrink: 0, fontSize: 10, cursor: 'pointer',
                          borderRadius: 4, padding: '3px 6px', fontWeight: lane.isNormRef ? 700 : 500,
                          background: lane.isNormRef ? '#854d0e' : '#1e293b',
                          color: lane.isNormRef ? '#fde68a' : '#94a3b8',
                          border: lane.isNormRef ? '1px solid #ca8a04' : '1px solid #475569',
                        }}>{lane.isNormRef ? `CTRL${ctrlNum}` : 'CTRL'}</button>
                      <button onClick={() => updateLane(lane.id, { active: !lane.active })}
                        title={lane.active ? 'Exclude this lane' : 'Include this lane'}
                        style={{ flexShrink: 0, fontSize: 10, cursor: 'pointer', borderRadius: 4, padding: '3px 5px', border: 'none',
                          background: lane.active ? '#1e293b' : '#0f172a', color: lane.active ? '#4ade80' : '#475569' }}>
                        {lane.active ? '●' : '○'}
                      </button>
                      <button onClick={(e) => { e.stopPropagation(); removeLane(lane.id) }} title={lane.deleted ? 'Restore lane' : 'Remove lane'} style={{ ...btnSmall, background: lane.deleted ? '#14532d' : '#7f1d1d', color: lane.deleted ? '#86efac' : '#fca5a5', flexShrink: 0, padding: '3px 6px', pointerEvents: 'auto' }}>
                        {lane.deleted ? '↩' : '×'}
                      </button>
                    </div>
                    <div style={{ display: 'flex', gap: 4, paddingLeft: 20, alignItems: 'center', flexWrap: 'wrap' }}>
                      <input type="number" value={lane.unit === 'none' ? '' : (lane.concentration ?? '')}
                        onChange={e => updateLane(lane.id, { concentration: e.target.value ? Number(e.target.value) : null })}
                        disabled={lane.unit === 'none'}
                        placeholder={lane.unit === 'none' ? 'none' : TIME_UNITS.has(lane.unit) ? 'time' : CONC_UNITS.has(lane.unit) ? 'conc' : 'value'}
                        style={{ ...inputStyle, width: 72, opacity: lane.unit === 'none' ? 0.35 : 1 }} />
                      <div style={{ display: 'flex', flexDirection: 'column', gap: 3 }}>
                        <select value={lane.unit} onChange={e => {
                          const newUnit = e.target.value as ConcentrationUnit
                          const patch: Partial<Lane> = { unit: newUnit }
                          if (newUnit === 'none') patch.concentration = null
                          if (li === 0) {
                            setLanes(prev => prev.map(l => ({ ...l, unit: newUnit, ...(newUnit === 'none' ? { concentration: null } : {}) })))
                          } else {
                            updateLane(lane.id, patch)
                          }
                        }} style={{ ...inputStyle, width: 72, padding: '4px 2px' }}>
                          {UNIT_OPTIONS.map(u => <option key={u} value={u}>{u === 'unit' ? 'unit' : u === 'none' ? 'None' : u}</option>)}
                        </select>
                        {lane.unit === 'custom' && (
                          <input value={lane.customUnit}
                            onChange={e => updateLane(lane.id, { customUnit: e.target.value })}
                            placeholder="unit name"
                            style={{ ...inputStyle, width: 72 }} />
                        )}
                      </div>
                      <button
                        onClick={() => ctrlLanes.length > 1 && !lane.isNormRef && updateLane(lane.id, { normGroup: (lane.normGroup % ctrlLanes.length) + 1 })}
                        title="Click to change which control this lane normalizes to"
                        style={{ fontSize: 9, padding: '2px 5px', background: '#0f172a', color: '#7dd3fc', border: '1px solid #334155', borderRadius: 3, cursor: ctrlLanes.length > 1 && !lane.isNormRef ? 'pointer' : 'default', flexShrink: 0, whiteSpace: 'nowrap', visibility: ctrlLanes.length > 1 && !lane.isNormRef ? 'visible' : 'hidden' }}>
                        ▸ CTRL{lane.normGroup}
                      </button>
                    </div>
                  </div>
                )
              })
              })()}

              {seriesList.length > 0 && (
                <div style={{ marginTop: 10, background: '#0f172a', borderRadius: 6, padding: '8px 10px', boxSizing: 'border-box', width: '100%' }}>
                  <div style={{ fontSize: 10, color: '#64748b', marginBottom: 6, textTransform: 'uppercase', letterSpacing: '0.05em' }}>Series names</div>
                  {seriesList.map((s, gi) => (
                    <div key={s.id} style={{ display: 'flex', alignItems: 'center', gap: 6, marginBottom: 4, minWidth: 0 }}>
                      <div style={{ width: 10, height: 10, borderRadius: 2, flexShrink: 0, background: SERIES_COLORS[gi % SERIES_COLORS.length] }} />
                      <span style={{ fontSize: 11, color: '#64748b', width: 44, flexShrink: 0 }}>CTRL{gi + 1}:</span>
                      <input
                        type="text"
                        value={s.name}
                        onChange={e => setSeriesList(prev => prev.map((x, i) => i === gi ? { ...x, name: e.target.value } : x))}
                        style={{ ...inputStyle, fontSize: 11, padding: '3px 6px', flex: 1, minWidth: 0 }}
                      />
                    </div>
                  ))}
                </div>
              )}
            </SideSection>

            <SideSection title="Band Detection & Approval" collapsible>
              <button onClick={runDetection} disabled={detecting}
                style={{ ...btnPrimary, width: '100%', opacity: detecting ? 0.6 : 1, marginBottom: 12 }}>
                {detecting ? 'Detecting…' : '⟳ Re-run autodetection'}
              </button>
              <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 4 }}>
                <label style={{ fontSize: 11, color: '#94a3b8', flexShrink: 0 }}>Box padding</label>
                <input type="number" min={0} max={100} value={bandPadding}
                  onChange={e => setBandPadding(Math.max(0, Math.min(100, Number(e.target.value))))}
                  style={{ ...inputStyle, width: 48, fontSize: 11, padding: '2px 4px' }} />
                <span style={{ fontSize: 11, color: '#64748b' }}>% per side</span>
              </div>
              <p style={{ fontSize: 10, color: '#475569', marginBottom: 10, lineHeight: 1.4 }}>
                Padding added around the detected band signal on each side. Updates all boxes in real time.
              </p>
              <p style={{ fontSize: 11, color: '#64748b', marginBottom: 8, lineHeight: 1.5 }}>
                Click a box to select. Drag to move, corner handle to resize, circle handle to rotate. Arrow keys nudge selected box.
              </p>
              <p style={{ fontSize: 11, color: '#94a3b8', marginBottom: 10, lineHeight: 1.5 }}>
                Approve each strip once all boxes are correctly placed.
              </p>
              {strips.map(strip => (
                <div key={strip.id} style={{ background: '#0f172a', borderRadius: 6, padding: '8px 10px', marginBottom: 8, borderLeft: `3px solid ${strip.color}` }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 4 }}>
                    <span style={{ fontSize: 12, fontWeight: 600, color: strip.color }}>{strip.name}</span>
                    <button
                      onClick={() => setStrips(prev => prev.map(s => s.id === strip.id ? { ...s, approved: !s.approved } : s))}
                      style={{ ...btnSmall, background: strip.approved ? '#166534' : '#334155', color: strip.approved ? '#86efac' : '#e2e8f0', fontWeight: 600 }}>
                      {strip.approved ? '✓ Approved' : 'Approve'}
                    </button>
                  </div>
                  <div style={{ display: 'flex', gap: 12, marginBottom: 6 }}>
                    <label style={{ display: 'flex', alignItems: 'center', gap: 5, fontSize: 11, cursor: 'pointer' }}>
                      <input type="checkbox" checked={strip.isNegCtrl}
                        onChange={e => setStrips(prev => prev.map(s => s.id === strip.id ? { ...s, isNegCtrl: e.target.checked } : s))} />
                      <span style={{ color: strip.isNegCtrl ? '#f87171' : '#64748b' }}>Neg ctrl</span>
                    </label>
                    <label style={{ display: 'flex', alignItems: 'center', gap: 5, fontSize: 11, cursor: 'pointer' }}
                      title="Mark as loading control — other strips will be divided by this strip's intensities per lane">
                      <input type="checkbox" checked={strip.isLoadingCtrl}
                        onChange={e => setStrips(prev => prev.map(s =>
                          s.id === strip.id
                            ? { ...s, isLoadingCtrl: e.target.checked }
                            // only one strip can be loading ctrl at a time
                            : { ...s, isLoadingCtrl: false }
                        ))} />
                      <span style={{ color: strip.isLoadingCtrl ? '#34d399' : '#64748b' }}>Loading ctrl</span>
                    </label>
                  </div>
                  <div style={{ display: 'flex', gap: 8 }}>
                    <div>
                      <div style={{ fontSize: 10, color: '#64748b', marginBottom: 2 }}>W (px)</div>
                      <input type="number" min={2} value={Math.round(strip.boxW)}
                        onChange={e => setStrips(prev => prev.map(s => s.id === strip.id ? { ...s, boxW: Math.max(2, Number(e.target.value)), approved: false } : s))}
                        style={{ ...inputStyle, width: 68 }} />
                    </div>
                    <div>
                      <div style={{ fontSize: 10, color: '#64748b', marginBottom: 2 }}>H (px)</div>
                      <input type="number" min={2} value={Math.round(strip.boxH)}
                        onChange={e => setStrips(prev => prev.map(s => s.id === strip.id ? { ...s, boxH: Math.max(2, Number(e.target.value)), approved: false } : s))}
                        style={{ ...inputStyle, width: 68 }} />
                    </div>
                  </div>
                </div>
              ))}
              {strips.length > 0 && !allApproved && (
                <p style={{ fontSize: 11, color: '#f59e0b', marginTop: 4 }}>{strips.filter(s => !s.approved).length} strip(s) pending approval.</p>
              )}
              {allApproved && <p style={{ fontSize: 11, color: '#86efac', marginTop: 4 }}>All approved — quantitation active.</p>}
            </SideSection>

            <SideSection title="Background Subtraction" collapsible optional>
              <label style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: 12, cursor: 'pointer', marginBottom: 8 }}>
                <input type="checkbox" checked={useBgSubtract} onChange={e => setUseBgSubtract(e.target.checked)} />
                Subtract background
              </label>
              {useBgSubtract && (<>
                <p style={{ fontSize: 12, color: '#94a3b8', marginBottom: 8, lineHeight: 1.5 }}>
                  Background (Bg) boxes match strip colors. Click to select, then drag or use arrow keys to position.
                </p>
                {strips.map(strip => (
                  <div key={strip.id} style={{ display: 'flex', alignItems: 'center', gap: 6, marginBottom: 6 }}>
                    <div style={{ width: 8, height: 8, borderRadius: 2, background: strip.color, flexShrink: 0 }} />
                    <span style={{ fontSize: 12, flex: 1, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>{strip.name}</span>
                    <span style={{ fontSize: 11, color: strip.bgBox ? '#86efac' : '#94a3b8' }}>
                      {strip.bgBox ? 'placed' : 'not placed'}
                    </span>
                  </div>
                ))}
              </>)}
            </SideSection>

            {stackImages.length > 1 && strips.length > 0 && (
              <SideSection title="Curated Strip Export" collapsible>
                <p style={{ fontSize: 10, color: '#94a3b8', lineHeight: 1.5, marginBottom: 10 }}>
                  For each antibody strip, choose which image in the stack to use for the final export. For example, use a short-exposure image for bright bands and a long-exposure image for faint ones. The curated table below will show only the strips you assign here.
                </p>
                {/* Counter */}
                <div style={{ fontSize: 12, fontWeight: 600, marginBottom: 10, color: stripSelection.size === strips.length ? '#4ade80' : '#f97316' }}>
                  {stripSelection.size} / {strips.length} strips assigned
                </div>
                {/* Per-strip dropdown */}
                {strips.map(s => (
                  <div key={s.id} style={{ display: 'flex', alignItems: 'center', gap: 6, marginBottom: 6 }}>
                    <div style={{ width: 8, height: 8, borderRadius: 2, background: s.color, flexShrink: 0 }} />
                    <span style={{ fontSize: 11, flex: 1, minWidth: 0, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>{s.name}</span>
                    <select
                      value={stripSelection.get(s.id) ?? ''}
                      onChange={e => {
                        const val = e.target.value
                        setStripSelection(prev => {
                          const next = new Map(prev)
                          if (val) next.set(s.id, val); else next.delete(s.id)
                          return next
                        })
                      }}
                      style={{ ...inputStyle, fontSize: 10, padding: '2px 4px', width: 110, flexShrink: 0 }}>
                      <option value="">— none —</option>
                      {stackImages.map((si, idx) => (
                        <option key={si.id} value={si.id}>Img {idx + 1}: {si.fileName.length > 14 ? si.fileName.slice(0, 12) + '…' : si.fileName}</option>
                      ))}
                    </select>
                  </div>
                ))}
                {/* Add more images */}
                <div style={{ borderTop: '1px solid #1e293b', marginTop: 8, paddingTop: 8 }}>
                  <label style={{ display: 'block', cursor: 'pointer', position: 'relative', overflow: 'hidden' }}>
                    <div style={{ ...btnSmall, width: '100%', textAlign: 'center', fontSize: 11 }}>+ Add image(s) to stack</div>
                    <input type="file" multiple={!isMobile} accept="image/*,.pdf,.tif,.tiff"
                      style={isMobile
                        ? { position: 'absolute', inset: 0, opacity: 0, cursor: 'pointer', fontSize: 0 }
                        : { display: 'none' }}
                      onChange={handleAddToStack} />
                  </label>
                  {uploadError && <div style={{ fontSize: 10, color: '#f87171', marginTop: 4, wordBreak: 'break-word' }}>{uploadError}</div>}
                </div>
              </SideSection>
            )}
            </div>)}
        </div>

        {/* Canvas + Spreadsheet */}
        <div ref={containerRef} style={{ flex: 1, overflowY: 'auto', padding: 16, paddingBottom: isMobile ? 60 : 16, minWidth: 0, position: 'relative', display: isMobile && mobileTab !== 'canvas' ? 'none' : undefined }}>
          {/* Hidden zero-height div for stable width measurement, unaffected by canvas overflow */}
          <div ref={measureRef} style={{ position: 'absolute', top: 0, left: 0, right: 0, height: 0, pointerEvents: 'none' }} />
          {/* Canvas + stack nav — sticky so image stays visible while tables scroll below */}
          <div style={{ position: 'sticky', top: 0, zIndex: 10, background: '#0f172a', paddingBottom: 12, marginLeft: -16, marginRight: -16, paddingLeft: 16, paddingRight: 16 }}>
            {/* Image stack navigation bar */}
            {stackImages.length > 1 && (
              <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 8, padding: '6px 10px', background: '#0c2240', border: '1px solid #0ea5e9', borderRadius: 6, fontSize: 12 }}>
                <button
                  onClick={() => setCurrentStackIdx(i => Math.max(0, i - 1))}
                  disabled={currentStackIdx === 0}
                  style={{ ...btnSmall, padding: '2px 8px', fontSize: 14, lineHeight: 1, opacity: currentStackIdx === 0 ? 0.3 : 1 }}>
                  ‹
                </button>
                <span style={{ color: '#e2e8f0', fontWeight: 600 }}>Image {currentStackIdx + 1} of {stackImages.length}</span>
                <span style={{ color: '#64748b', fontSize: 11, flex: 1, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                  {stackImages[currentStackIdx]?.fileName}
                </span>
                {(() => {
                  const selImgId = stackImages[currentStackIdx]?.id
                  const assignedStrips = strips.filter(s => stripSelection.get(s.id) === selImgId)
                  return assignedStrips.length > 0 ? (
                    <span style={{ fontSize: 10, color: '#4ade80', flexShrink: 0 }}>
                      {assignedStrips.map(s => s.name).join(', ')}
                    </span>
                  ) : null
                })()}
                <button
                  onClick={() => setCurrentStackIdx(i => Math.min(stackImages.length - 1, i + 1))}
                  disabled={currentStackIdx === stackImages.length - 1}
                  style={{ ...btnSmall, padding: '2px 8px', fontSize: 14, lineHeight: 1, opacity: currentStackIdx === stackImages.length - 1 ? 0.3 : 1 }}>
                  ›
                </button>
              </div>
            )}
            {imgSrc ? (
              <div>
                <div ref={canvasScrollWrapRef} style={{ overflowX: 'auto' }}>
                  <canvas ref={canvasRef} width={canvasDisplayW} height={canvasDisplayH}
                    style={{ display: 'block', border: '1px solid #334155', borderRadius: 6, cursor: canvasCursor }}
                    onMouseDown={onMouseDown} />
                </div>
                {/* Zoom control — below canvas, left-aligned */}
                <div style={{ display: 'flex', alignItems: 'center', gap: 1, marginTop: 4 }}>
                  <span style={{ fontSize: 10, color: '#64748b', marginRight: 4 }}>Zoom</span>
                  <button
                    onClick={() => setZoomPct(z => Math.max(10, Math.round((z - 10) / 5) * 5))}
                    style={{ width: 18, height: 18, lineHeight: '16px', textAlign: 'center', fontSize: 13, fontWeight: 700,
                      background: '#1e293b', border: '1px solid #334155', color: '#94a3b8', cursor: 'pointer', padding: 0, borderRadius: 3 }}>
                    −
                  </button>
                  <input
                    type="number" min={10} max={200} value={zoomPct}
                    onChange={e => setZoomPct(Math.max(10, Math.min(200, Number(e.target.value))))}
                    style={{ width: 36, fontSize: 11, textAlign: 'center', background: '#1e293b', border: '1px solid #334155',
                      borderRadius: 3, color: '#e2e8f0', outline: 'none', padding: '1px 2px', MozAppearance: 'textfield' } as React.CSSProperties} />
                  <span style={{ fontSize: 10, color: '#64748b' }}>%</span>
                  <button
                    onClick={() => setZoomPct(z => Math.min(200, Math.round((z + 10) / 5) * 5))}
                    style={{ width: 18, height: 18, lineHeight: '16px', textAlign: 'center', fontSize: 13, fontWeight: 700,
                      background: '#1e293b', border: '1px solid #334155', color: '#94a3b8', cursor: 'pointer', padding: 0, borderRadius: 3 }}>
                    +
                  </button>
                </div>
              </div>
            ) : (
              <div style={{ height: 400, border: '1px dashed #334155', borderRadius: 8, display: 'flex', alignItems: 'center', justifyContent: 'center', color: '#475569', fontSize: 14 }}>
                Upload an image to begin
              </div>
            )}
          </div>
          {allApproved && strips.length > 0 && activeLanes.length > 0 && (
            <div style={{ textAlign: 'right', padding: '6px 0 0' }}>
              <button
                onClick={() => tablesRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' })}
                style={{ fontSize: 10, padding: '2px 10px', background: '#1e293b', color: '#38bdf8', border: '1px solid #334155', borderRadius: 4, cursor: 'pointer' }}>
                ↓ Data tables & strip exports
              </button>
            </div>
          )}
          {allApproved && strips.length > 0 && activeLanes.length > 0 && (<>
            <div ref={tablesRef} />
            <DataTable strips={strips} activeLanes={activeLanes} quantResults={quantResults} imgFileName={imgFileName} />
            <SimpleTable strips={strips} activeLanes={activeLanes} quantResults={quantResults} imgFileName={imgFileName} />
            {stackQuantResults !== null && stripSelection.size > 0 && (() => {
              const baseFileName = stackImages[0]?.fileName ?? imgFileName
              // Pre-compute items so both the preview and buildRows use the same resolved data
              const curatedItems = strips
                .map(s => {
                  const imgId = stripSelection.get(s.id)
                  if (!imgId) return null
                  const si = stackImages.find(x => x.id === imgId)
                  const qr = stackQuantResults.get(imgId)?.get(s.id)
                  if (!si || !qr) return null
                  return { strip: s, si, qr }
                })
                .filter((x): x is { strip: Strip; si: StackImage; qr: QuantResult } => x !== null)
              return (
                <div style={{ marginTop: 16, padding: '10px 14px', background: '#1e293b', borderRadius: 8, border: '1px solid #334155' }}>
                  <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 8 }}>
                    <span style={{ fontSize: 12, fontWeight: 600, color: '#7dd3fc' }}>
                      Curated Strip Export — {curatedItems.length}/{strips.length} strips with data
                    </span>
                    <ExportCSV
                      defaultFilename={`${experimentName ? experimentName + '_' : ''}${baseFileName}_curated_stack`}
                      buildRowsWide={() => {
                        const laneUnit = (l: Lane) => l.unit === 'custom' ? l.customUnit : l.unit
                        const laneColHeader = (l: Lane, i: number) => {
                          const u = laneUnit(l)
                          const concStr = l.concentration !== null
                            ? (u === 'unit' || u === 'none' ? String(l.concentration) : `${l.concentration} ${u}`)
                            : null
                          if (l.label && concStr) return `${l.label} ${concStr}`
                          return l.label || concStr || `Lane ${i + 1}`
                        }
                        const rows: string[][] = [['Source Image', 'Antibody', 'Metric', 'Background', ...activeLanes.map(laneColHeader)]]
                        const fmt = (n: number) => Number.isFinite(n) ? n.toFixed(3) : ''
                        for (const { strip, si, qr } of curatedItems) {
                          rows.push([si.fileName, strip.name, 'Raw Total', fmt(qr.bgTotal), ...qr.rawTotals.map(fmt)])
                          rows.push([si.fileName, strip.name, 'BG Subtracted', fmt(qr.bgTotal), ...qr.bgSubValues.map(fmt)])
                          rows.push([si.fileName, strip.name, 'Normalized', '', ...qr.signals.map(fmt)])
                        }
                        return rows
                      }}
                      buildRowsTidy={() => {
                        const laneUnit = (l: Lane) => l.unit === 'custom' ? l.customUnit : l.unit
                        const rows: string[][] = [['Source Image', 'Antibody', 'Lane', 'Label', 'Concentration', 'Unit', 'Background', 'Raw total intensity', 'After background sub', 'Signal (normalized)']]
                        for (const { strip, si, qr } of curatedItems) {
                          const bg = qr.bgTotal > 0 ? qr.bgTotal.toFixed(0) : ''
                          activeLanes.forEach((lane, i) => {
                            rows.push([
                              si.fileName,
                              strip.name,
                              String(i + 1),
                              lane.label,
                              lane.concentration !== null ? String(lane.concentration) : '',
                              laneUnit(lane),
                              bg,
                              qr.rawTotals[i]?.toFixed(0) ?? '',
                              qr.bgSubValues[i] !== undefined ? (qr.bgSubValues[i] >= 10 ? qr.bgSubValues[i].toFixed(0) : qr.bgSubValues[i].toFixed(1)) : '',
                              qr.signals[i]?.toFixed(3) ?? '',
                            ])
                          })
                        }
                        return rows
                      }}
                    />
                  </div>
                  {curatedItems.length === 0 ? (
                    <div style={{ fontSize: 11, color: '#f87171' }}>No data found — ensure all selected strips are approved and the stack images share the same dimensions.</div>
                  ) : (
                    <div style={{ overflowX: 'auto', paddingBottom: 14 }}>
                      <table style={{ fontSize: 10, borderCollapse: 'collapse', width: '100%' }}>
                        <thead>
                          <tr>
                            <th style={{ textAlign: 'left', padding: '3px 6px', color: '#64748b', borderBottom: '1px solid #334155', whiteSpace: 'nowrap' }}>Image</th>
                            <th style={{ textAlign: 'left', padding: '3px 6px', color: '#64748b', borderBottom: '1px solid #334155', whiteSpace: 'nowrap' }}>Antibody</th>
                            <th style={{ textAlign: 'left', padding: '3px 6px', color: '#64748b', borderBottom: '1px solid #334155', whiteSpace: 'nowrap' }}>Metric</th>
                            {activeLanes.map(l => (
                              <th key={l.id} style={{ textAlign: 'right', padding: '3px 6px', color: '#64748b', borderBottom: '1px solid #334155', whiteSpace: 'nowrap' }}>{l.label || '?'}</th>
                            ))}
                          </tr>
                        </thead>
                        <tbody>
                          {curatedItems.flatMap(({ strip, si, qr }) => [
                            <tr key={`${strip.id}-raw`}>
                              <td style={{ padding: '3px 6px', color: '#94a3b8', whiteSpace: 'nowrap' }}>{si.fileName}</td>
                              <td style={{ padding: '3px 6px', whiteSpace: 'nowrap' }}>
                                <span style={{ display: 'inline-flex', alignItems: 'center', gap: 4 }}>
                                  <span style={{ width: 6, height: 6, borderRadius: 1, background: strip.color, flexShrink: 0, display: 'inline-block' }} />
                                  <span style={{ color: strip.color }}>{strip.name}</span>
                                </span>
                              </td>
                              <td style={{ padding: '3px 6px', color: '#64748b', whiteSpace: 'nowrap' }}>Raw</td>
                              {qr.rawTotals.map((v, i) => (
                                <td key={i} style={{ textAlign: 'right', padding: '3px 6px', color: '#94a3b8' }}>
                                  {Number.isFinite(v) ? v.toFixed(0) : '—'}
                                </td>
                              ))}
                            </tr>,
                            <tr key={`${strip.id}-norm`} style={{ borderBottom: '1px solid #1e293b' }}>
                              <td style={{ padding: '3px 6px' }} />
                              <td style={{ padding: '3px 6px' }} />
                              <td style={{ padding: '3px 6px', color: '#64748b', whiteSpace: 'nowrap' }}>Normalized</td>
                              {qr.signals.map((v, i) => (
                                <td key={i} style={{ textAlign: 'right', padding: '3px 6px', color: '#e2e8f0' }}>
                                  {Number.isFinite(v) ? v.toFixed(3) : '—'}
                                </td>
                              ))}
                            </tr>,
                          ])}
                        </tbody>
                      </table>
                    </div>
                  )}
                </div>
              )
            })()}
            <div style={{ marginTop: 16, padding: '10px 14px', background: '#1e293b', borderRadius: 8, border: '1px solid #334155' }}>
              <span style={{ fontSize: 12, fontWeight: 600, color: '#7dd3fc' }}>Export Strip TIFFs</span>
              <div style={{ fontSize: 11, color: '#64748b', marginTop: 2, marginBottom: 6 }}>
                {stackImages.length > 1
                  ? `One TIFF per strip · uses assigned stack image · 16-bit · original pixel values · no overlays`
                  : `One TIFF per strip · 16-bit · original pixel values · no overlays`}
              </div>
              <div style={{ fontSize: 11, color: '#94a3b8', marginBottom: 8, lineHeight: 1.5 }}>
                TIFFs are exported as raw pixel values from the original image. If your image has bright bands on a dark background (e.g. fluorescence), tick the box below to invert — giving the dark-bands-on-white appearance of a traditional western blot.
              </div>
              <label style={{ display: 'flex', alignItems: 'center', gap: 7, fontSize: 11, cursor: 'pointer', marginBottom: 8 }}>
                <input type="checkbox" checked={exportInverted} onChange={e => setExportInverted(e.target.checked)} />
                <span style={{ color: exportInverted ? '#7dd3fc' : '#94a3b8' }}>Export inverted (dark bands on white background)</span>
              </label>
              {zipFilenameEditing !== null ? (
                <div style={{ display: 'flex', gap: 4, alignItems: 'center' }}>
                  <input value={zipFilenameEditing} onChange={e => setZipFilenameEditing(e.target.value)} autoFocus
                    onKeyDown={e => {
                      if (e.key === 'Enter') { exportStripTIFFs(zipFilenameEditing); setZipFilenameEditing(null) }
                      if (e.key === 'Escape') setZipFilenameEditing(null)
                    }}
                    style={{ flex: 1, fontSize: 11, padding: '2px 6px', background: '#0f172a', color: '#e2e8f0', border: '1px solid #475569', borderRadius: 4 }} />
                  <span style={{ fontSize: 10, color: '#64748b', flexShrink: 0 }}>.zip</span>
                  <button onClick={() => { exportStripTIFFs(zipFilenameEditing); setZipFilenameEditing(null) }}
                    style={{ fontSize: 10, padding: '2px 8px', background: '#0ea5e9', color: '#fff', border: 'none', borderRadius: 3, cursor: 'pointer', flexShrink: 0 }}>
                    Download
                  </button>
                  <button onClick={() => setZipFilenameEditing(null)}
                    style={{ fontSize: 10, padding: '2px 6px', background: '#334155', color: '#94a3b8', border: 'none', borderRadius: 3, cursor: 'pointer' }}>
                    ✕
                  </button>
                </div>
              ) : (
                <button onClick={() => setZipFilenameEditing((experimentName ? sanitizeFilename(experimentName) + '_' : '') + sanitizeFilename(imgFileName || 'blot') + '_strips')}
                  style={{ padding: '5px 14px', background: '#0c4a6e', color: '#7dd3fc', border: '1px solid #0ea5e9', borderRadius: 6, cursor: 'pointer', fontSize: 12, fontWeight: 600 }}>
                  Download ZIP
                </button>
              )}
            </div>
          </>)}
        </div>

        {/* Plots */}
        <div style={{ width: isMobile ? '100%' : (plotsExpanded ? 500 : 310), flexShrink: 0, borderLeft: isMobile ? 'none' : '1px solid #1e293b', display: isMobile && mobileTab !== 'plots' ? 'none' : 'flex', flexDirection: 'column', transition: 'width 0.2s', minHeight: 0, paddingBottom: isMobile ? 60 : 0 }}>
          <div style={{ padding: '8px 12px', borderBottom: '1px solid #1e293b', display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
            <span style={{ display: 'flex', alignItems: 'baseline', gap: 6 }}>
              <span style={{ fontSize: 12, fontWeight: 600, color: '#7dd3fc' }}>Plot Preview</span>
              <span style={{ fontSize: 9, color: '#94a3b8' }}>— not publication quality</span>
            </span>
            {!isMobile && <button onClick={() => setPlotsExpanded(p => !p)} style={{ ...btnSmall, fontSize: 11 }}>
              {plotsExpanded ? '→ collapse' : '← expand'}
            </button>}
          </div>

          {/* Global plot controls */}
          <div style={{ padding: '8px 12px', borderBottom: '1px solid #1e293b', display: 'flex', flexDirection: 'column', gap: 7 }}>
            <div style={{ display: 'flex', gap: 4 }}>
              {(['scatter', 'bar'] as const).map(t => (
                <button key={t} onClick={() => setPlotType(t)} style={{
                  flex: 1, padding: '3px 0', borderRadius: 4, border: 'none', cursor: 'pointer', fontSize: 11, fontWeight: 600,
                  background: plotType === t ? '#0ea5e9' : '#1e293b',
                  color: plotType === t ? '#fff' : '#64748b',
                }}>
                  {t === 'scatter' ? 'Scatter' : 'Bar'}
                </button>
              ))}
            </div>
            {plotType === 'scatter' && (<>
              <label style={{ display: 'flex', alignItems: 'center', gap: 7, fontSize: 12, cursor: 'pointer' }}>
                <input type="checkbox" checked={connectLines} onChange={e => setConnectLines(e.target.checked)} />
                Connect points with lines
              </label>
              <label style={{ display: 'flex', alignItems: 'center', gap: 7, fontSize: 12, cursor: 'pointer' }}>
                <input type="checkbox" checked={showDoseResponse} onChange={e => setShowDoseResponse(e.target.checked)} />
                Dose-response curves (semilog + EC50)
              </label>
              {showDoseResponse && (
                <div style={{ display: 'flex', alignItems: 'center', gap: 6, paddingLeft: 4 }}>
                  <span style={{ fontSize: 11, color: '#94a3b8', flexShrink: 0 }}>Fit:</span>
                  <select value={fitType} onChange={e => setFitType(e.target.value as FitType)}
                    style={{ ...inputStyle, fontSize: 11, padding: '2px 4px', flex: 1 }}>
                    <option value="4pl">4PL (sigmoidal)</option>
                    <option value="3pl">3PL (bottom = 0)</option>
                    <option value="linear">Linear</option>
                    <option value="log-linear">Log-linear</option>
                  </select>
                </div>
              )}
            </>)}
            <label style={{ display: 'flex', alignItems: 'center', gap: 7, fontSize: 12, cursor: 'pointer' }}>
              <input type="checkbox" checked={overlapPlots} onChange={e => setOverlapPlots(e.target.checked)} />
              Overlap plots?
            </label>
            {activeLanes.filter(l => l.isNormRef).length > 1 && (
              <div>
                <label style={{ display: 'flex', alignItems: 'center', gap: 7, fontSize: 12, cursor: 'pointer' }}>
                  <input type="checkbox" checked={!overlapGroups} onChange={e => setOverlapGroups(!e.target.checked)} />
                  Show each series in its own plot
                </label>
                <div style={{ fontSize: 10, color: '#475569', marginTop: 2, marginLeft: 19 }}>
                  Unchecked: all series overlaid on one plot per antibody
                </div>
              </div>
            )}
            <div style={{ display: 'flex', flexDirection: 'column', gap: 4, marginTop: 2 }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                <span style={{ fontSize: 11, color: '#94a3b8', width: 46, flexShrink: 0 }}>X label</span>
                <input value={xAxisLabel} onChange={e => setXAxisLabel(e.target.value)}
                  placeholder="auto" style={{ ...inputStyle, flex: 1, fontSize: 11, padding: '3px 6px' }} />
              </div>
              <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                <span style={{ fontSize: 11, color: '#94a3b8', width: 46, flexShrink: 0 }}>Y label</span>
                <input value={yAxisLabel} onChange={e => setYAxisLabel(e.target.value)}
                  placeholder="auto" style={{ ...inputStyle, flex: 1, fontSize: 11, padding: '3px 6px' }} />
              </div>
            </div>
          </div>

          <div style={{ overflowY: 'auto', flex: 1, padding: 8 }}>
            {allApproved && strips.length > 0 && activeLanes.length > 0 ? (<>

              {overlapPlots && overlapStrips.length >= 2 && (
                plotType === 'scatter' ? (
                  <CombinedPlot
                    strips={strips.filter(s => overlapStrips.includes(s.id))}
                    activeLanes={activeLanes}
                    quantResults={quantResults}
                    showDoseResponse={showDoseResponse}
                    fitType={fitType}
                    width={plotsExpanded ? 470 : 282}
                    connectLines={connectLines}
                    seriesList={seriesList}
                    xAxisLabel={xAxisLabel}
                    yAxisLabel={yAxisLabel}
                  />
                ) : (
                  <CombinedBarPlot
                    strips={strips.filter(s => overlapStrips.includes(s.id))}
                    activeLanes={activeLanes}
                    quantResults={quantResults}
                    width={plotsExpanded ? 470 : 282}
                  />
                )
              )}

              {strips.map(strip => {
                const ax = getAxisSettings(strip.id)
                const plotW = plotsExpanded ? 470 : 282
                const sigs = quantResults.get(strip.id)?.signals ?? []
                return (
                  <div key={strip.id} style={{ marginBottom: 14 }}>
                    {overlapPlots && (
                      <label style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: 11, color: strip.color, cursor: 'pointer', marginBottom: 2, paddingLeft: 2 }}>
                        <input type="checkbox"
                          checked={overlapStrips.includes(strip.id)}
                          onChange={e => setOverlapStrips(prev => e.target.checked
                            ? [...prev, strip.id] : prev.filter(id => id !== strip.id))} />
                        Include in combined plot
                      </label>
                    )}
                    {plotType === 'scatter' ? (
                      <PlotStrip
                        strip={strip} activeLanes={activeLanes}
                        signals={sigs}
                        width={plotW}
                        axisSettings={ax}
                        showDoseResponse={showDoseResponse}
                        fitType={fitType}
                        overlapGroups={overlapGroups}
                        seriesList={seriesList}
                        connectLines={connectLines}
                        xAxisLabel={xAxisLabel}
                        yAxisLabel={yAxisLabel}
                      />
                    ) : (
                      <BarPlot
                        strip={strip} activeLanes={activeLanes}
                        signals={sigs}
                        width={plotW}
                        axisSettings={ax}
                        seriesList={seriesList}
                        ctrlOrderMap={(() => {
                          const m = new Map<string, number>()
                          lanes.filter(l => l.isNormRef).forEach((l, i) => m.set(l.id, i))
                          return m
                        })()}
                      />
                    )}
                    {/* Axis controls */}
                    <div style={{ background: '#0f172a', borderRadius: 4, padding: '6px 8px', fontSize: 11 }}>
                      <div style={{ fontSize: 10, color: '#475569', marginBottom: 5 }}>Axis overrides — leave blank for auto</div>
                      <div style={{ display: 'flex', alignItems: 'center', gap: 4, marginBottom: 4 }}>
                        <span style={{ color: '#64748b', fontSize: 10, width: 32 }}>Y min</span>
                        <input type="number" value={ax.yMin}
                          onChange={e => patchAxisSettings(strip.id, { yMin: Number(e.target.value) })}
                          style={{ ...inputStyle, width: 48, fontSize: 10, padding: '2px 4px' }} />
                        <span style={{ color: '#475569', fontSize: 10 }}>max</span>
                        <input type="number" placeholder="auto" value={ax.yMax ?? ''}
                          onChange={e => patchAxisSettings(strip.id, { yMax: e.target.value ? Number(e.target.value) : null })}
                          style={{ ...inputStyle, width: 48, fontSize: 10, padding: '2px 4px' }} />
                        <span style={{ color: '#475569', fontSize: 10, marginLeft: 2 }}>ticks</span>
                        <input type="number" min={2} max={20} placeholder="auto"
                          value={ax.yNdiv ?? ''}
                          onChange={e => patchAxisSettings(strip.id, { yNdiv: e.target.value ? Number(e.target.value) : null })}
                          style={{ ...inputStyle, width: 40, fontSize: 10, padding: '2px 4px' }} />
                      </div>
                      {plotType === 'scatter' && (
                      <div style={{ display: 'flex', alignItems: 'center', gap: 4 }}>
                        <span style={{ color: '#64748b', fontSize: 10, width: 32 }}>X min</span>
                        <input type="number" placeholder="auto" value={ax.xMin ?? ''}
                          onChange={e => patchAxisSettings(strip.id, { xMin: e.target.value ? Number(e.target.value) : null })}
                          style={{ ...inputStyle, width: 48, fontSize: 10, padding: '2px 4px' }} />
                        <span style={{ color: '#475569', fontSize: 10 }}>max</span>
                        <input type="number" placeholder="auto" value={ax.xMax ?? ''}
                          onChange={e => patchAxisSettings(strip.id, { xMax: e.target.value ? Number(e.target.value) : null })}
                          style={{ ...inputStyle, width: 48, fontSize: 10, padding: '2px 4px' }} />
                        <span style={{ color: '#475569', fontSize: 10, marginLeft: 2 }}>ticks</span>
                        <input type="number" min={2} max={20} placeholder="auto"
                          value={ax.xNdiv ?? ''}
                          onChange={e => patchAxisSettings(strip.id, { xNdiv: e.target.value ? Number(e.target.value) : null })}
                          style={{ ...inputStyle, width: 40, fontSize: 10, padding: '2px 4px' }} />
                      </div>
                      )}
                    </div>
                  </div>
                )
              })}
            </>) : (
              <div style={{ fontSize: 12, color: '#475569', padding: 12, lineHeight: 1.6 }}>
                {strips.length > 0 && !allApproved ? 'Approve all strips to enable quantitation.' : 'Complete steps 1–3 to see plots.'}
              </div>
            )}
          </div>
        </div>

      </div>

      {/* Mobile tab bar — fixed at bottom so it's always visible */}
      {isMobile && (
        <div style={{ display: 'flex', borderTop: '1px solid #1e293b', background: '#0f172a', flexShrink: 0, position: 'fixed', bottom: 0, left: 0, right: 0, zIndex: 100 }}>
          {([
            { id: 'sidebar', label: 'Sidebar' },
            { id: 'canvas',  label: 'Canvas' },
            { id: 'plots',   label: 'Plots' },
          ] as const).map(tab => (
            <button key={tab.id} onClick={() => setMobileTab(tab.id)} style={{
              flex: 1, padding: '12px 4px', border: 'none', cursor: 'pointer',
              fontSize: 12, fontWeight: 600,
              background: mobileTab === tab.id ? '#1e293b' : 'transparent',
              color: mobileTab === tab.id ? '#38bdf8' : '#64748b',
              borderTop: mobileTab === tab.id ? '2px solid #0ea5e9' : '2px solid transparent',
            }}>
              {tab.label}
            </button>
          ))}
        </div>
      )}

    </div>
    </ExperimentNameContext.Provider>
  )
}

// ─── Slider helper ────────────────────────────────────────────────────────────

function Slider({ label, value, min, max, onChange }: { label: string; value: number; min: number; max: number; onChange: (v: number) => void }) {
  return (
    <div style={{ marginBottom: 8 }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 3 }}>
        <span style={{ fontSize: 11, color: '#94a3b8' }}>{label}</span>
        <span style={{ fontSize: 11, color: '#e2e8f0' }}>{value}%</span>
      </div>
      <input type="range" min={min} max={max} value={value} onChange={e => onChange(Number(e.target.value))}
        style={{ width: '100%', accentColor: '#38bdf8' }} />
    </div>
  )
}

// ─── EC50 value formatter ─────────────────────────────────────────────────────

function fmtEC50(v: number): string {
  const abs = Math.abs(v)
  if (abs >= 0.001 && abs < 10000) return v.toPrecision(3)
  return v.toExponential(2)
}

// ─── Helper: run a fit on positive-x data, return curve + EC50 ───────────────
// Caller must pass only positive xs (zeros are excluded before calling).

function computeFit(
  xs: number[], ys: number[], fitType: FitType,
  curveXMin?: number  // extend curve left to this x (e.g. pseudoZeroX) if provided
): { fxs: number[]; fys: number[]; ec50Label: string; ec50Val: number | null } | null {
  if (xs.length < 2) return null
  const xMin = Math.min(...xs), xMax = Math.max(...xs)
  if (xMin <= 0) return null  // guard: caller should filter, but be safe
  const curveStart = (curveXMin && curveXMin > 0 && curveXMin < xMin) ? curveXMin : xMin

  // Log-spaced x range for the curve line
  const logRange = (n: number) => Array.from({ length: n }, (_, i) =>
    curveStart * Math.pow(xMax / curveStart, i / (n - 1)))

  if (fitType === '4pl') {
    if (xs.length < 4) return null
    const fit = fit4PL(xs, ys)
    if (!fit) return null
    const fxs = logRange(200)
    return {
      fxs, fys: fxs.map(x => fourPL(x, fit.bottom, fit.top, fit.ec50, fit.hillSlope)),
      ec50Label: `EC50 = ${fmtEC50(fit.ec50)}`, ec50Val: fit.ec50
    }
  }

  if (fitType === '3pl') {
    if (xs.length < 3) return null
    const fit = fit3PL(xs, ys)
    if (!fit) return null
    const fxs = logRange(200)
    // 3PL: bottom fixed at 0, uses Motulsky form with HillSlope = -b (inhibition)
    return {
      fxs, fys: fxs.map(x => fourPL(x, 0, fit.a, fit.c, -fit.b)),
      ec50Label: `EC50 = ${fmtEC50(fit.c)}`, ec50Val: fit.c
    }
  }

  if (fitType === 'linear') {
    if (xs.length < 2) return null
    const fit = fitLinear(xs, ys)
    if (!fit) return null
    return {
      fxs: [xMin, xMax], fys: [fit.m * xMin + fit.b, fit.m * xMax + fit.b],
      ec50Label: `slope=${fit.m.toFixed(3)}`, ec50Val: null
    }
  }

  if (fitType === 'log-linear') {
    if (xs.length < 2) return null
    const fit = fitLogLinear(xs, ys)
    if (!fit) return null
    const fxs = logRange(100)
    return {
      fxs, fys: fxs.map(x => fit.m * Math.log10(x) + fit.b),
      ec50Label: `slope=${fit.m.toFixed(3)}`, ec50Val: null
    }
  }

  return null
}

// ─── Bar plot per strip ───────────────────────────────────────────────────────

function BarPlot({ strip, activeLanes, signals, width, axisSettings, seriesList, ctrlOrderMap }: {
  strip: Strip; activeLanes: Lane[]; signals: number[]; width: number
  axisSettings: PlotAxisSettings; seriesList?: Series[]; ctrlOrderMap?: Map<string, number>
}) {
  const experimentName = React.useContext(ExperimentNameContext)
  const divRef = useRef<HTMLDivElement>(null)
  useEffect(() => {
    if (!divRef.current) return
    const isNormalized = activeLanes.some(l => l.isNormRef)
    const hasConc = activeLanes.some(l => l.concentration !== null)
    const unit = activeLanes.find(l => l.concentration !== null)?.unit ?? ''
    // Build ctrl-lane numbering map (used only when natural labels still collide).
    const ctrlLanes = activeLanes.filter(l => l.isNormRef)
    const ctrlNumOf = new Map<string, number>()
    ctrlLanes.forEach((l, ci) => ctrlNumOf.set(l.id, ci + 1))
    // Compute the natural label for a lane (same logic for ctrl and non-ctrl).
    const naturalLabel = (l: Lane, i: number) => {
      const lbl = l.label || `Lane ${i + 1}`
      if (hasConc) {
        const concStr = l.concentration !== null
          ? (unit ? `${l.concentration} ${unit}` : String(l.concentration))
          : ''
        return concStr ? `${lbl} ${concStr}` : lbl
      }
      return lbl
    }
    // Ctrl lanes get "(ctrl)" appended; numbered when multiple ctrl groups exist.
    const ctrlNaturalLabels = activeLanes.map((l, i) => l.isNormRef ? `${naturalLabel(l, i)} (ctrl)` : null)
    const ctrlLabelCounts = new Map<string, number>()
    ctrlNaturalLabels.forEach(lbl => { if (lbl) ctrlLabelCounts.set(lbl, (ctrlLabelCounts.get(lbl) ?? 0) + 1) })
    const ctrlHasDupes = [...ctrlLabelCounts.values()].some(v => v > 1)
    const tickText = activeLanes.map((l, i) => {
      const base = naturalLabel(l, i)
      if (l.isNormRef) {
        const num = ctrlNumOf.get(l.id) ?? 1
        return ctrlHasDupes ? `${base} (ctrl${num})` : `${base} (ctrl)`
      }
      return base
    })
    // Use numeric lane indices as x-values so duplicate labels in different ctrl
    // groups never get merged by Plotly (it sums bars that share the same x-label).
    const xIndices = activeLanes.map((_, i) => i)
    const { yMin, yMax, yNdiv } = axisSettings
    // Color bars: control = muted, others = strip color
    const barColors = activeLanes.map(l =>
      l.isNormRef ? '#475569' : strip.color)

    // Series group labels: thin line + name above the relevant columns
    const hasSeriesNames = (seriesList ?? []).some(s => s.name.trim())
    const seriesShapes: object[] = []
    const seriesAnnotations: object[] = []
    if (hasSeriesNames) {
      // Build groups from visual position of ctrl lanes in activeLanes.
      // Use ctrlOrderMap to get each ctrl lane's index among ALL ctrl lanes
      // (including silenced ones) so seriesList names stay correctly aligned.
      const groups: { ctrlOrder: number; indices: number[] }[] = []
      let cur: { ctrlOrder: number; indices: number[] } | null = null
      activeLanes.forEach((l, i) => {
        if (l.isNormRef) {
          if (cur) groups.push(cur)
          const order = ctrlOrderMap?.get(l.id) ?? groups.length
          cur = { ctrlOrder: order, indices: [i] }
        } else if (cur) {
          cur.indices.push(i)
        }
      })
      if (cur) groups.push(cur)

      for (const { ctrlOrder, indices } of groups) {
        const name = seriesList?.[ctrlOrder]?.name?.trim() ?? ''
        if (!name) continue
        const idxs = indices
        const x0 = Math.min(...idxs) - 0.4
        const x1 = Math.max(...idxs) + 0.4
        seriesShapes.push({
          type: 'line', xref: 'x', yref: 'paper',
          x0, x1, y0: 1.04, y1: 1.04,
          line: { color: '#64748b', width: 1 },
        })
        seriesAnnotations.push({
          xref: 'x', yref: 'paper',
          x: (x0 + x1) / 2, y: 1.07,
          text: name, showarrow: false,
          font: { size: 8, color: '#94a3b8' },
          xanchor: 'center', yanchor: 'bottom',
        })
      }
    }

    Plotly.react(divRef.current, [{
      x: xIndices,
      y: signals,
      type: 'bar',
      marker: { color: barColors, line: { color: strip.color, width: 1 } },
      name: strip.name,
    } as Plotly.Data], {
      width, height: 220,
      paper_bgcolor: '#1e293b', plot_bgcolor: '#1e293b', font: { color: '#e2e8f0', size: 10 },
      margin: { t: hasSeriesNames ? 52 : 28, r: 8, b: 80, l: 52 },
      title: { text: experimentName ? `${experimentName} — ${strip.name}` : strip.name, font: { size: 12, color: strip.color } },
      xaxis: {
        tickmode: 'array', tickvals: xIndices, ticktext: tickText,
        gridcolor: '#334155', color: '#94a3b8', tickangle: -45, automargin: true,
      },
      yaxis: {
        title: isNormalized ? 'Signal / Control' : 'Signal (AU)',
        range: [yMin, yMax], gridcolor: '#334155', color: '#94a3b8',
        nticks: yNdiv ?? undefined, hoverformat: '.2f',
      },
      showlegend: false,
      shapes: seriesShapes as any,
      annotations: seriesAnnotations as any,
    }, { responsive: false, modeBarButtonsToRemove: ['toImage'] as any })
  }, [strip, activeLanes, signals, width, axisSettings, experimentName, seriesList, ctrlOrderMap])

  return (<>
    <div ref={divRef} style={{ width, height: 220 }} />
    <ExportPNG divRef={divRef} defaultTitle={experimentName ? `${experimentName}_${strip.name}_bar_chart` : `${strip.name}_bar_chart`} />
  </>)
}

// ─── Single ctrl group plot (used when groups are shown separately) ───────────

function SingleGroupPlot({ strip, groupLanes, groupSignals, groupLabel, seriesColor, width, showDoseResponse, fitType, axisSettings, connectLines, xAxisLabel, yAxisLabel }: {
  strip: Strip; groupLanes: Lane[]; groupSignals: number[]; groupLabel: string; seriesColor?: string; width: number
  showDoseResponse: boolean; fitType: FitType; axisSettings: PlotAxisSettings; connectLines?: boolean; xAxisLabel?: string; yAxisLabel?: string
}) {
  const experimentName = React.useContext(ExperimentNameContext)
  const divRef = useRef<HTMLDivElement>(null)
  useEffect(() => {
    if (!divRef.current) return
    const hasConc = groupLanes.some(l => l.concentration !== null)
    const unit = groupLanes.find(l => l.concentration !== null)?.unit ?? ''
    const isTimeUnit = unit === 'min' || unit === 'hr'
    const posConcs = hasConc ? groupLanes.map(l => l.concentration ?? 0).filter(c => c > 0) : []
    const hasPosConc = posConcs.length > 0
    const useLog = showDoseResponse && hasPosConc
    const pseudoZeroX = posConcs.length > 0 ? Math.min(...posConcs) / 10 : 0.01

    const plotXs: number[] = [], plotYs: number[] = [], fitXs: number[] = [], fitYs: number[] = []
    let nonCtrlCount = 0
    groupLanes.forEach((lane, i) => {
      // Skip the ctrl lane when it has no explicit concentration — its signal is
      // always 1.0 (the normalization reference) and placing it at a pseudo-x
      // position produces spurious ticks far from the actual data range.
      if (lane.isNormRef && lane.concentration === null) return
      nonCtrlCount++
      const rawConc = lane.concentration ?? 0
      const y = groupSignals[i] ?? 0
      if (hasConc) {
        plotXs.push(useLog && rawConc === 0 ? pseudoZeroX : rawConc)
        if (rawConc > 0) { fitXs.push(rawConc); fitYs.push(y) }
        else if (useLog && rawConc === 0) { fitXs.push(pseudoZeroX); fitYs.push(y) }
      } else { plotXs.push(nonCtrlCount) }
      plotYs.push(y)
    })

    const color = seriesColor ?? strip.color
    const traces: Plotly.Data[] = []
    const shapes: Partial<Plotly.Shape>[] = []
    const annotations: Partial<Plotly.Annotations>[] = []
    const traceMode = strip.isNegCtrl ? 'lines+markers' : (connectLines ? 'lines+markers' : 'markers')
    const traceLine = strip.isNegCtrl ? { color, width: 1.5, dash: 'dot' as const } : (connectLines ? { color, width: 1.5 } : undefined)
    traces.push({ x: plotXs, y: plotYs, mode: traceMode, type: 'scatter', name: groupLabel,
      marker: { color, size: 8 }, line: traceLine } as Plotly.Data)

    if (!strip.isNegCtrl && showDoseResponse && hasConc && hasPosConc && fitXs.length >= 2) {
      const result = computeFit(fitXs, fitYs, fitType, useLog ? pseudoZeroX : undefined)
      if (result) {
        traces.push({ x: result.fxs, y: result.fys, mode: 'lines', type: 'scatter',
          showlegend: false, line: { color, width: 2 } } as Plotly.Data)
        const dataXMin = Math.min(...fitXs), dataXMax = Math.max(...fitXs)
        if (result.ec50Val !== null && result.ec50Val >= dataXMin / 100 && result.ec50Val <= dataXMax * 100) {
          const ec50X = useLog ? Math.log10(result.ec50Val) : result.ec50Val
          shapes.push({ type: 'line', x0: ec50X, x1: ec50X, y0: 0, y1: 1, yref: 'paper',
            line: { color: color + 'aa', width: 1, dash: 'dash' } } as Partial<Plotly.Shape>)
          annotations.push({ x: ec50X, y: 0.95, yref: 'paper', xanchor: 'left',
            text: unit ? `EC50 = ${fmtEC50(result.ec50Val)} ${unit}` : `EC50 = ${fmtEC50(result.ec50Val)}`,
            showarrow: false, font: { size: 9, color },
            bgcolor: 'rgba(15,23,42,0.85)', bordercolor: color, borderwidth: 1, borderpad: 2,
          } as Partial<Plotly.Annotations>)
        }
      }
    }

    const { yMin, yMax, yNdiv, xMin, xMax, xNdiv } = axisSettings
    const dataYMax = plotYs.filter(isFinite).length > 0 ? Math.max(...plotYs.filter(isFinite)) : 1
    const effectiveYMax = yMax !== null ? yMax : Math.max(dataYMax * 1.15, 1.0)
    const uniqueLaneLabels = [...new Set(groupLanes.map(l => l.label?.trim()).filter(Boolean))]
    const autoLigand = uniqueLaneLabels.length === 1 ? uniqueLaneLabels[0] : ''
    const isCtrlId = /^CTRL\d+:/.test(groupLabel)
    const ligandName = (!isCtrlId && groupLabel) ? groupLabel : autoLigand
    const autoXTitle = hasConc
      ? (ligandName ? (unit ? `${ligandName} (${unit})` : ligandName) : (unit || 'value'))
      : 'Lane'
    const xTitle = xAxisLabel || autoXTitle
    let xRange: [number, number] | undefined
    const xRangeRaw = xMin !== null && xMax !== null ? [xMin, xMax] : null
    if (xRangeRaw) {
      xRange = useLog ? [Math.log10(Math.max(xRangeRaw[0], 1e-15)), Math.log10(Math.max(xRangeRaw[1], 1e-15))] : xRangeRaw as [number, number]
    } else if (useLog && posConcs.length > 0) {
      const hasZeroLane = groupLanes.some(l => l.concentration === 0)
      const xDataMin = hasZeroLane ? pseudoZeroX : Math.min(...posConcs)
      xRange = [Math.log10(xDataMin) - 0.2, Math.log10(Math.max(...posConcs)) + 0.3]
    }

    Plotly.react(divRef.current, traces, {
      width, height: 200,
      paper_bgcolor: '#1e293b', plot_bgcolor: '#1e293b', font: { color: '#e2e8f0', size: 10 },
      margin: { t: 24, r: 8, b: 44, l: 52 },
      title: { text: experimentName ? `${experimentName} — ${strip.name} — ${groupLabel}` : `${strip.name} — ${groupLabel}`, font: { size: 11, color } },
      xaxis: { title: xTitle, type: useLog ? 'log' : 'linear', gridcolor: '#334155', color: '#94a3b8', range: xRange, nticks: xNdiv ?? undefined },
      yaxis: { title: yAxisLabel || 'Signal / Control', range: [yMin, effectiveYMax], gridcolor: '#334155', color: '#94a3b8', nticks: yNdiv ?? undefined, hoverformat: '.2f' },
      showlegend: false, shapes: shapes as Plotly.Shape[], annotations: annotations as Plotly.Annotations[],
    }, { responsive: false, modeBarButtonsToRemove: ['toImage'] as any })
  }, [strip, groupLanes, groupSignals, groupLabel, seriesColor, width, showDoseResponse, fitType, axisSettings, connectLines, xAxisLabel, yAxisLabel, experimentName])

  return (<>
    <div ref={divRef} style={{ width, height: 200 }} />
    <ExportPNG divRef={divRef} defaultTitle={experimentName ? `${experimentName}_${strip.name}_${groupLabel}_scatter_plot` : `${strip.name}_${groupLabel}_scatter_plot`} />
  </>)
}

// ─── Plot per strip ───────────────────────────────────────────────────────────

function PlotStrip({ strip, activeLanes, signals, width, axisSettings, showDoseResponse, fitType, overlapGroups, seriesList, connectLines, xAxisLabel, yAxisLabel }: {
  strip: Strip; activeLanes: Lane[]; signals: number[]; width: number
  axisSettings: PlotAxisSettings; showDoseResponse: boolean; fitType: FitType; overlapGroups: boolean
  seriesList: Series[]; connectLines: boolean; xAxisLabel?: string; yAxisLabel?: string
}) {
  const experimentName = React.useContext(ExperimentNameContext)
  const divRef = useRef<HTMLDivElement>(null)

  // Compute groups at render time so the conditional below can use them
  type Group = { laneIdxs: number[]; ctrlIdx: number | null; label: string }
  const groups: Group[] = []
  {
    // Group lanes by normGroup number rather than by ctrl position, so a ctrl
    // lane in the middle doesn't split the series in two.
    const ctrlLanesList = activeLanes.filter(l => l.isNormRef)
    const numGroups = Math.max(1, ctrlLanesList.length)
    for (let g = 1; g <= numGroups; g++) {
      const ctrlForGroup = ctrlLanesList[g - 1]
      const laneIdxs: number[] = []
      let ctrlIdx: number | null = null
      activeLanes.forEach((lane, i) => {
        const belongs = lane.isNormRef
          ? lane.id === ctrlForGroup?.id
          : (lane.normGroup ?? 1) === g
        if (belongs) {
          laneIdxs.push(i)
          if (lane.isNormRef) ctrlIdx = laneIdxs.length - 1
        }
      })
      if (laneIdxs.length > 0) {
        const ctrlName = ctrlForGroup?.label || `Group ${g}`
        groups.push({ laneIdxs, ctrlIdx, label: `CTRL${g}: ${ctrlName}` })
      }
    }
  }

  useEffect(() => {
    if (!divRef.current || !overlapGroups) return

    // Re-derive groups inside the effect (pure computation — cheap)
    type G = { laneIdxs: number[]; ctrlIdx: number | null; label: string }
    const effGroups: G[] = []
    {
      const ctrlLanesList = activeLanes.filter(l => l.isNormRef)
      const numGroups = Math.max(1, ctrlLanesList.length)
      for (let g = 1; g <= numGroups; g++) {
        const ctrlForGroup = ctrlLanesList[g - 1]
        const laneIdxs: number[] = []
        let ctrlIdx: number | null = null
        activeLanes.forEach((lane, i) => {
          const belongs = lane.isNormRef
            ? lane.id === ctrlForGroup?.id
            : (lane.normGroup ?? 1) === g
          if (belongs) {
            laneIdxs.push(i)
            if (lane.isNormRef) ctrlIdx = laneIdxs.length - 1
          }
        })
        if (laneIdxs.length > 0) {
          const ctrlName = ctrlForGroup?.label || `Group ${g}`
          effGroups.push({ laneIdxs, ctrlIdx, label: ctrlLanesList.length > 1 ? `CTRL${g}: ${ctrlName}` : strip.name })
        }
      }
    }

    const hasConc = activeLanes.some(l => l.concentration !== null)
    const unit = activeLanes.find(l => l.concentration !== null)?.unit ?? ''
    const isNormalized = activeLanes.some(l => l.isNormRef)
    const posConcs = hasConc ? activeLanes.map(l => l.concentration ?? 0).filter(c => c > 0) : []
    const hasPosConc = posConcs.length > 0
    const useLog = showDoseResponse && hasPosConc
    // Pseudo x position for zero-concentration lanes on log scale
    const pseudoZeroX = posConcs.length > 0 ? Math.min(...posConcs) / 10 : 0.01

    const traces: Plotly.Data[] = []
    const shapes: Partial<Plotly.Shape>[] = []
    const annotations: Partial<Plotly.Annotations>[] = []

    const multiSeries = effGroups.length > 1
    effGroups.forEach((g, gi) => {
      // All series use the strip's color — shapes differentiate them.
      const color = strip.color
      const symbol = SERIES_SYMBOLS[gi % SERIES_SYMBOLS.length]
      const traceName = seriesList[gi]?.name || (gi === 0 ? strip.name : g.label)
      const refSignal = g.ctrlIdx !== null ? (signals[g.laneIdxs[g.ctrlIdx]] ?? 1) : null

      const plotXs: number[] = []
      const plotYs: number[] = []
      const fitXs: number[] = []
      const fitYs: number[] = []

      g.laneIdxs.forEach(globalIdx => {
        const lane = activeLanes[globalIdx]
        const rawConc = lane.concentration ?? 0
        const rawY = signals[globalIdx] ?? 0
        const y = (refSignal && refSignal > 0) ? rawY / refSignal : rawY

        if (hasConc) {
          // On log scale, zeros go to pseudo position; otherwise plot at 0
          plotXs.push(useLog && rawConc === 0 ? pseudoZeroX : rawConc)
          // Include positive concentrations in fit; also include 0-conc ctrl at pseudoZeroX so it anchors the top plateau
          if (rawConc > 0) { fitXs.push(rawConc); fitYs.push(y) }
          else if (useLog && rawConc === 0) { fitXs.push(pseudoZeroX); fitYs.push(y) }
        } else {
          plotXs.push(globalIdx + 1)
        }
        plotYs.push(y)
      })

      // Negative controls: show as connected line, no curve fit
      const traceMode = strip.isNegCtrl ? 'lines+markers' : (connectLines ? 'lines+markers' : 'markers')
      const traceLine = strip.isNegCtrl ? { color, width: 1.5, dash: 'dot' as const } : (connectLines ? { color, width: 1.5 } : undefined)
      traces.push({ x: plotXs, y: plotYs, mode: traceMode, type: 'scatter', name: traceName,
        marker: { color, size: 8, symbol }, line: traceLine } as Plotly.Data)

      if (!strip.isNegCtrl && showDoseResponse && hasConc && hasPosConc && fitXs.length >= 2) {
        const result = computeFit(fitXs, fitYs, fitType, useLog ? pseudoZeroX : undefined)
        if (result) {
          traces.push({
            x: result.fxs, y: result.fys,
            mode: 'lines', type: 'scatter',
            showlegend: false,
            line: { color, width: 2 }
          } as Plotly.Data)
          // EC50 vertical line + annotation — only draw if EC50 is within the data range.
          // An out-of-range EC50 (extrapolated far outside data) would force Plotly to
          // extend the x-axis to include it, causing absurd tick values (e.g. 10^41).
          const dataXMin = Math.min(...fitXs), dataXMax = Math.max(...fitXs)
          if (result.ec50Val !== null &&
              result.ec50Val >= dataXMin / 100 && result.ec50Val <= dataXMax * 100) {
            // On log-scale axes, Plotly expects shape/annotation x in log10 space, not raw data.
            const ec50X = useLog ? Math.log10(result.ec50Val) : result.ec50Val
            shapes.push({
              type: 'line',
              x0: ec50X, x1: ec50X,
              y0: 0, y1: 1, yref: 'paper',
              line: { color: color + 'aa', width: 1, dash: 'dash' }
            } as Partial<Plotly.Shape>)
            annotations.push({
              x: ec50X,
              y: 0.97 - gi * 0.12,
              yref: 'paper',
              xanchor: 'left',
              text: unit ? `EC50 = ${fmtEC50(result.ec50Val)} ${unit}` : `EC50 = ${fmtEC50(result.ec50Val)}`,
              showarrow: false,
              font: { size: 9, color },
              bgcolor: 'rgba(15,23,42,0.85)',
              bordercolor: color,
              borderwidth: 1,
              borderpad: 2,
            } as Partial<Plotly.Annotations>)
          }
        }
      }
    })

    const xaxisType: 'log' | 'linear' = useLog ? 'log' : 'linear'
    const isTimeUnit = unit === 'min' || unit === 'hr'
    // Derive ligand name for x-axis: explicit series name wins; otherwise auto-derive
    // from lane labels only if all lanes in the group share one unique label.
    const singleSeriesName = (() => {
      if (multiSeries) return ''
      if (seriesList[0]?.name) return seriesList[0].name
      const g0 = effGroups[0]
      if (!g0) return ''
      const labels = [...new Set(g0.laneIdxs.map(i => activeLanes[i]?.label?.trim()).filter(Boolean))]
      return labels.length === 1 ? labels[0] : ''
    })()
    const autoXTitle = hasConc
      ? (singleSeriesName ? (unit ? `${singleSeriesName} (${unit})` : singleSeriesName) : (unit || 'value'))
      : 'Lane'
    const xTitle = xAxisLabel || autoXTitle
    const yTitle = yAxisLabel || (isNormalized ? 'Signal / Control' : 'Signal (AU)')

    const { yMin, yMax, yNdiv, xMin, xMax, xNdiv } = axisSettings

    // Auto y range: compute max plotted y across all groups (accounting for per-group normalization).
    const allPlotYs = effGroups.flatMap(g => {
      const ref = g.ctrlIdx !== null ? (signals[g.laneIdxs[g.ctrlIdx]] ?? 1) : null
      return g.laneIdxs.map(i => { const v = signals[i] ?? 0; return (ref && ref > 0) ? v / ref : v })
    }).filter(y => isFinite(y))
    const dataYMax = allPlotYs.length > 0 ? Math.max(...allPlotYs) : 1
    const effectiveYMax = yMax !== null ? yMax : Math.max(dataYMax * 1.15, 1.0)

    // X range: when user hasn't set explicit limits, use data-driven range with small log padding
    // so data fills the plot rather than clustering against one edge.
    const xRangeRaw = xMin !== null && xMax !== null ? [xMin, xMax] : null
    let xRange: [number, number] | undefined
    if (xRangeRaw) {
      xRange = useLog
        ? [Math.log10(Math.max(xRangeRaw[0], 1e-15)), Math.log10(Math.max(xRangeRaw[1], 1e-15))]
        : xRangeRaw as [number, number]
    } else if (useLog && posConcs.length > 0) {
      const hasZeroLane = activeLanes.some(l => l.concentration === 0)
      const xDataMin = hasZeroLane ? pseudoZeroX : Math.min(...posConcs)
      const xDataMax = Math.max(...posConcs)
      xRange = [Math.log10(xDataMin) - 0.2, Math.log10(xDataMax) + 0.3]
    }

    Plotly.react(divRef.current, traces, {
      width, height: 220,
      paper_bgcolor: '#1e293b', plot_bgcolor: '#1e293b', font: { color: '#e2e8f0', size: 10 },
      margin: { t: 28, r: 8, b: multiSeries ? 80 : 44, l: 52 },
      title: { text: experimentName ? `${experimentName} — ${strip.name}` : strip.name, font: { size: 12, color: strip.color } },
      xaxis: {
        title: { text: xTitle, standoff: 4 }, type: xaxisType, gridcolor: '#334155', color: '#94a3b8',
        range: xRange,
        nticks: xNdiv ?? undefined,
      },
      yaxis: {
        title: yTitle, range: [yMin, effectiveYMax], gridcolor: '#334155', color: '#94a3b8',
        nticks: yNdiv ?? undefined, hoverformat: '.2f',
      },
      showlegend: multiSeries,
      legend: { orientation: 'h', x: 0.5, xanchor: 'center', y: -0.28, yanchor: 'top', font: { size: 9 }, itemwidth: 18 },
      shapes: shapes as Plotly.Shape[],
      annotations: annotations as Plotly.Annotations[],
    }, { responsive: false, modeBarButtonsToRemove: ['toImage'] as any })
  }, [strip, activeLanes, signals, width, axisSettings, showDoseResponse, fitType, overlapGroups, seriesList, connectLines, xAxisLabel, yAxisLabel, experimentName])

  // Separate-groups mode: render one SingleGroupPlot per ctrl group
  if (!overlapGroups && groups.length > 1) {
    return (
      <div>
        {groups.map((g, gi) => (
          <SingleGroupPlot
            key={gi}
            strip={strip}
            groupLanes={g.laneIdxs.map(i => activeLanes[i])}
            groupSignals={g.laneIdxs.map(i => signals[i] ?? 0)}
            groupLabel={seriesList[gi]?.name || g.label || `Group ${gi + 1}`}
            seriesColor={SERIES_COLORS[gi % SERIES_COLORS.length]}
            width={width}
            showDoseResponse={showDoseResponse}
            fitType={fitType}
            axisSettings={axisSettings}
            connectLines={connectLines}
            xAxisLabel={xAxisLabel}
            yAxisLabel={yAxisLabel}
          />
        ))}
      </div>
    )
  }

  return (<>
    <div ref={divRef} style={{ width, height: 220 }} />
    <ExportPNG divRef={divRef} defaultTitle={experimentName ? `${experimentName}_${strip.name}_scatter_plot` : `${strip.name}_scatter_plot`} />
  </>)
}

// ─── Combined bar plot (overlap, grouped by lane) ────────────────────────────

function CombinedBarPlot({ strips, activeLanes, quantResults, width }: {
  strips: Strip[]
  activeLanes: Lane[]
  quantResults: Map<string, QuantResult>
  width: number
}) {
  const experimentName = React.useContext(ExperimentNameContext)
  const divRef = useRef<HTMLDivElement>(null)
  useEffect(() => {
    if (!divRef.current || strips.length === 0) return
    const hasConc = activeLanes.some(l => l.concentration !== null)
    const unit = activeLanes.find(l => l.concentration !== null)?.unit ?? ''
    const isNormalized = activeLanes.some(l => l.isNormRef)

    // Same x-label logic as BarPlot — unique label per lane so Plotly doesn't merge bars.
    const ctrlLanes = activeLanes.filter(l => l.isNormRef)
    const ctrlNumOf = new Map<string, number>()
    ctrlLanes.forEach((l, ci) => ctrlNumOf.set(l.id, ci + 1))
    const naturalLabel = (l: Lane, i: number) => {
      const lbl = l.label || `Lane ${i + 1}`
      if (hasConc) {
        const concStr = l.concentration !== null
          ? (unit ? `${l.concentration} ${unit}` : String(l.concentration))
          : ''
        return concStr ? `${lbl} ${concStr}` : lbl
      }
      return lbl
    }
    const ctrlNaturalLabels = activeLanes.map((l, i) => l.isNormRef ? `${naturalLabel(l, i)} (ctrl)` : null)
    const ctrlLabelCounts = new Map<string, number>()
    ctrlNaturalLabels.forEach(lbl => { if (lbl) ctrlLabelCounts.set(lbl, (ctrlLabelCounts.get(lbl) ?? 0) + 1) })
    const ctrlHasDupes = [...ctrlLabelCounts.values()].some(v => v > 1)
    const tickText = activeLanes.map((l, i) => {
      const base = naturalLabel(l, i)
      if (l.isNormRef) {
        const num = ctrlNumOf.get(l.id) ?? 1
        return ctrlHasDupes ? `${base} (ctrl${num})` : `${base} (ctrl)`
      }
      return base
    })
    // Use numeric lane indices as x-values to guarantee each lane gets its own
    // bar position even when two lanes share the same label (e.g. two runs with
    // identical timepoints). Plotly sums bars that share the same x-label.
    const xIndices = activeLanes.map((_, i) => i)

    // One trace per strip, colored by strip color
    const traces: Plotly.Data[] = strips.map(strip => {
      const sigs = quantResults.get(strip.id)?.signals ?? []
      return {
        x: xIndices,
        y: sigs,
        type: 'bar',
        name: strip.name,
        marker: { color: strip.color, line: { color: strip.color, width: 1 } },
      } as Plotly.Data
    })

    const allYs = strips.flatMap(s => quantResults.get(s.id)?.signals ?? []).filter(isFinite)
    const dataYMax = allYs.length > 0 ? Math.max(...allYs) : 1
    const effectiveYMax = Math.max(dataYMax * 1.15, 1.0)

    Plotly.react(divRef.current, traces, {
      width, height: 280,
      paper_bgcolor: '#1e293b', plot_bgcolor: '#1e293b', font: { color: '#e2e8f0', size: 10 },
      margin: { t: 28, r: 8, b: 80, l: 52 },
      title: { text: experimentName ? `${experimentName} — Combined` : 'Combined', font: { size: 12, color: '#e2e8f0' } },
      barmode: 'group',
      xaxis: {
        tickmode: 'array', tickvals: xIndices, ticktext: tickText,
        gridcolor: '#334155', color: '#94a3b8', tickangle: -45, automargin: true,
      },
      yaxis: {
        title: isNormalized ? 'Signal / Control' : 'Signal (AU)',
        range: [0, effectiveYMax], gridcolor: '#334155', color: '#94a3b8', hoverformat: '.2f',
      },
      showlegend: true,
      legend: { font: { size: 9 } },
    }, { responsive: false, modeBarButtonsToRemove: ['toImage'] as any })
  }, [strips, activeLanes, quantResults, width, experimentName])

  const comboTitle = `combo_${strips.map(s => s.name).join('_')}`
  return (<>
    <div ref={divRef} style={{ width, height: 280, borderBottom: '1px solid #334155' }} />
    <ExportPNG divRef={divRef} defaultTitle={experimentName ? `${experimentName}_${comboTitle}_bar_chart` : `${comboTitle}_bar_chart`} />
  </>)
}

// ─── Combined (overlap) plot ──────────────────────────────────────────────────

function CombinedPlot({ strips, activeLanes, quantResults, showDoseResponse, fitType, width, connectLines, seriesList, xAxisLabel, yAxisLabel }: {
  strips: Strip[]
  activeLanes: Lane[]
  quantResults: Map<string, QuantResult>
  showDoseResponse: boolean
  fitType: FitType
  width: number
  connectLines: boolean
  seriesList: Series[]
  xAxisLabel?: string
  yAxisLabel?: string
}) {
  const experimentName = React.useContext(ExperimentNameContext)
  const divRef = useRef<HTMLDivElement>(null)
  useEffect(() => {
    if (!divRef.current || strips.length === 0) return
    const hasConc = activeLanes.some(l => l.concentration !== null)
    const unit = activeLanes.find(l => l.concentration !== null)?.unit ?? ''
    const posConcs = hasConc ? activeLanes.map(l => l.concentration ?? 0).filter(c => c > 0) : []
    const hasPosConc = posConcs.length > 0
    const useLog = showDoseResponse && hasPosConc
    const pseudoZeroX = posConcs.length > 0 ? Math.min(...posConcs) / 10 : 0.01
    const traces: Plotly.Data[] = []
    const shapes: Partial<Plotly.Shape>[] = []
    const annotations: Partial<Plotly.Annotations>[] = []

    // Build ctrl groups from activeLanes (same logic as PlotStrip)
    type G = { laneIdxs: number[]; ctrlIdx: number | null; label: string }
    const ctrlLanesList = activeLanes.filter(l => l.isNormRef)
    const numGroups = Math.max(1, ctrlLanesList.length)
    const effGroups: G[] = []
    for (let g = 1; g <= numGroups; g++) {
      const ctrlForGroup = ctrlLanesList[g - 1]
      const laneIdxs: number[] = []
      let ctrlIdx: number | null = null
      activeLanes.forEach((lane, i) => {
        const belongs = lane.isNormRef
          ? lane.id === ctrlForGroup?.id
          : (lane.normGroup ?? 1) === g
        if (belongs) { laneIdxs.push(i); if (lane.isNormRef) ctrlIdx = laneIdxs.length - 1 }
      })
      if (laneIdxs.length > 0) effGroups.push({ laneIdxs, ctrlIdx, label: ctrlForGroup?.label || `Group ${g}` })
    }
    const multiSeries = effGroups.length > 1

    let annotIdx = 0
    strips.forEach((strip) => {
      const qr = quantResults.get(strip.id); if (!qr) return
      const signals = qr.signals

      effGroups.forEach((g, gi) => {
        const symbol = SERIES_SYMBOLS[gi % SERIES_SYMBOLS.length]
        const refSignal = g.ctrlIdx !== null ? (signals[g.laneIdxs[g.ctrlIdx]] ?? 1) : null

        const plotXs: number[] = []
        const plotYs: number[] = []
        const fitXs: number[] = []
        const fitYs: number[] = []

        g.laneIdxs.forEach(globalIdx => {
          const lane = activeLanes[globalIdx]
          const rawConc = lane.concentration ?? 0
          const rawY = signals[globalIdx] ?? 0
          const y = (refSignal && refSignal > 0) ? rawY / refSignal : rawY
          if (hasConc) {
            plotXs.push(useLog && rawConc === 0 ? pseudoZeroX : rawConc)
            if (rawConc > 0) { fitXs.push(rawConc); fitYs.push(y) }
          } else {
            plotXs.push(globalIdx + 1)
          }
          plotYs.push(y)
        })

        const groupLabel = seriesList[gi]?.name || g.label
        const traceName = multiSeries ? `${strip.name}: ${groupLabel}` : strip.name
        const traceMode = strip.isNegCtrl ? 'lines+markers' : (connectLines ? 'lines+markers' : 'markers')
        const traceLine = strip.isNegCtrl
          ? { color: strip.color, width: 1.5, dash: 'dot' as const }
          : (connectLines ? { color: strip.color, width: 1.5 } : undefined)

        traces.push({
          x: plotXs, y: plotYs, mode: traceMode, type: 'scatter',
          name: traceName,
          marker: { color: strip.color, size: 8, symbol },
          line: traceLine,
        } as Plotly.Data)

        if (!strip.isNegCtrl && showDoseResponse && hasConc && hasPosConc && fitXs.length >= 2) {
          const result = computeFit(fitXs, fitYs, fitType, useLog ? pseudoZeroX : undefined)
          if (result) {
            traces.push({
              x: result.fxs, y: result.fys, mode: 'lines', type: 'scatter',
              showlegend: false,
              line: { color: strip.color, width: 2, dash: 'dot' }
            } as Plotly.Data)
            const dataXMin = Math.min(...fitXs), dataXMax = Math.max(...fitXs)
            if (result.ec50Val !== null &&
                result.ec50Val >= dataXMin / 100 && result.ec50Val <= dataXMax * 100) {
              const ec50X = useLog ? Math.log10(result.ec50Val) : result.ec50Val
              shapes.push({ type: 'line', x0: ec50X, x1: ec50X, y0: 0, y1: 1, yref: 'paper', line: { color: strip.color + '88', width: 1, dash: 'dash' } } as Partial<Plotly.Shape>)
              annotations.push({
                x: ec50X, y: 0.97 - annotIdx * 0.1, yref: 'paper', xanchor: 'left',
                text: unit ? `${traceName} EC50 = ${fmtEC50(result.ec50Val)} ${unit}` : `${traceName} EC50 = ${fmtEC50(result.ec50Val)}`,
                showarrow: false, font: { size: 8, color: strip.color },
                bgcolor: 'rgba(15,23,42,0.85)', bordercolor: strip.color, borderwidth: 1, borderpad: 2,
              } as Partial<Plotly.Annotations>)
              annotIdx++
            }
          }
        }
      })
    })

    // Auto y range — account for per-group normalization
    const allPlotYs: number[] = []
    strips.forEach(strip => {
      const qr = quantResults.get(strip.id); if (!qr) return
      effGroups.forEach(g => {
        const refSignal = g.ctrlIdx !== null ? (qr.signals[g.laneIdxs[g.ctrlIdx]] ?? 1) : null
        g.laneIdxs.forEach(i => {
          const rawY = qr.signals[i] ?? 0
          const y = (refSignal && refSignal > 0) ? rawY / refSignal : rawY
          if (isFinite(y)) allPlotYs.push(y)
        })
      })
    })
    const dataYMax = allPlotYs.length > 0 ? Math.max(...allPlotYs) : 1
    const effectiveYMax = Math.max(dataYMax * 1.15, 1.0)

    // Explicit x range for log scale
    let xRangeCombined: [number, number] | undefined
    if (useLog && posConcs.length > 0) {
      const hasZeroLane = activeLanes.some(l => l.concentration === 0)
      const xDataMin = hasZeroLane ? pseudoZeroX : Math.min(...posConcs)
      const xDataMax = Math.max(...posConcs)
      xRangeCombined = [Math.log10(xDataMin) - 0.2, Math.log10(xDataMax) + 0.3]
    }

    const legendBelow = multiSeries || strips.length > 2
    Plotly.react(divRef.current, traces, {
      width, height: legendBelow ? 280 : 250,
      paper_bgcolor: '#1e293b', plot_bgcolor: '#1e293b', font: { color: '#e2e8f0', size: 10 },
      margin: { t: 28, r: 8, b: legendBelow ? 80 : 44, l: 52 },
      title: { text: experimentName ? `${experimentName} — Combined` : 'Combined', font: { size: 12, color: '#e2e8f0' } },
      xaxis: { title: xAxisLabel || (hasConc ? (unit || 'value') : 'Lane'), type: useLog ? 'log' : 'linear', gridcolor: '#334155', color: '#94a3b8', range: xRangeCombined },
      yaxis: { title: yAxisLabel || 'Signal / Control', range: [0, effectiveYMax], gridcolor: '#334155', color: '#94a3b8', hoverformat: '.2f' },
      showlegend: true,
      legend: legendBelow
        ? { orientation: 'h', x: 0.5, xanchor: 'center', y: -0.28, yanchor: 'top', font: { size: 9 }, itemwidth: 18 }
        : { font: { size: 9 } },
      shapes: shapes as Plotly.Shape[],
      annotations: annotations as Plotly.Annotations[],
    }, { responsive: false, modeBarButtonsToRemove: ['toImage'] as any })
  }, [strips, activeLanes, quantResults, showDoseResponse, fitType, width, connectLines, seriesList, xAxisLabel, yAxisLabel, experimentName])

  const comboTitle = `combo_${strips.map(s => s.name).join('_')}`
  return (<>
    <div ref={divRef} style={{ width, height: 250, borderBottom: '1px solid #334155' }} />
    <ExportPNG divRef={divRef} defaultTitle={experimentName ? `${experimentName}_${comboTitle}_scatter_plot` : `${comboTitle}_scatter_plot`} />
  </>)
}

// ─── Levels editor (histogram + draggable Lo / Mid / Hi markers) ─────────────

function LevelsEditor({
  histData, lo, mid, hi, onChange,
}: {
  histData: number[] | null
  lo: number; mid: number; hi: number
  onChange: (lo: number, mid: number, hi: number) => void
}) {
  const cvRef = useRef<HTMLCanvasElement>(null)
  const dragging = useRef<'lo' | 'mid' | 'hi' | null>(null)

  useEffect(() => {
    const canvas = cvRef.current
    if (!canvas) return
    const W = canvas.width, H = canvas.height - 10  // reserve 10px for handles at bottom
    const ctx = canvas.getContext('2d')!
    ctx.clearRect(0, 0, canvas.width, canvas.height)
    ctx.fillStyle = '#0f172a'
    ctx.fillRect(0, 0, canvas.width, canvas.height)
    if (histData) {
      const maxCount = Math.max(...histData, 1)
      const barW = canvas.width / 256
      for (let i = 0; i < 256; i++) {
        const barH = Math.round((Math.log1p(histData[i]) / Math.log1p(maxCount)) * H)
        ctx.fillStyle = '#334155'
        ctx.fillRect(i * barW, H - barH, Math.max(1, barW), barH)
      }
    }
    const W2 = canvas.width
    const lx = Math.round(lo / 255 * (W2 - 1))
    const hx = Math.round(hi / 255 * (W2 - 1))
    const mx = Math.round(lx + ((mid - lo) / (hi - lo || 1)) * (hx - lx))
    const drawMarker = (x: number, color: string, fillColor: string) => {
      ctx.strokeStyle = color; ctx.lineWidth = 1.5
      ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, H); ctx.stroke()
      ctx.fillStyle = fillColor; ctx.strokeStyle = color; ctx.lineWidth = 1
      ctx.beginPath()
      ctx.moveTo(x - 5, canvas.height); ctx.lineTo(x + 5, canvas.height)
      ctx.lineTo(x, H + 2); ctx.closePath()
      ctx.fill(); ctx.stroke()
    }
    drawMarker(lx, '#94a3b8', '#1e293b')   // Lo — dark
    drawMarker(hx, '#e2e8f0', '#e2e8f0')   // Hi — white
    drawMarker(mx, '#38bdf8', '#0f172a')   // Mid — cyan
  }, [histData, lo, mid, hi])

  const valFromClientX = (clientX: number) => {
    const r = cvRef.current!.getBoundingClientRect()
    return Math.max(0, Math.min(255, Math.round((clientX - r.left) / r.width * 255)))
  }

  const onMouseDown = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const v = valFromClientX(e.clientX)
    const r = cvRef.current!.getBoundingClientRect()
    const lx = lo / 255 * r.width
    const hx = hi / 255 * r.width
    const mx = lx + ((mid - lo) / (hi - lo || 1)) * (hx - lx)
    const clientX = e.clientX - r.left
    const dLo = Math.abs(clientX - lx)
    const dHi = Math.abs(clientX - hx)
    const dMid = Math.abs(clientX - mx)
    void v
    if (dLo <= dHi && dLo <= dMid) dragging.current = 'lo'
    else if (dHi <= dMid) dragging.current = 'hi'
    else dragging.current = 'mid'
    e.preventDefault()
  }

  const onMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!dragging.current) return
    const v = valFromClientX(e.clientX)
    if (dragging.current === 'lo') {
      const newLo = Math.min(v, hi - 2)
      onChange(newLo, Math.round(newLo + (hi - newLo) / 2), hi)
    } else if (dragging.current === 'hi') {
      const newHi = Math.max(v, lo + 2)
      onChange(lo, Math.round(lo + (newHi - lo) / 2), newHi)
    } else {
      onChange(lo, Math.max(lo + 1, Math.min(hi - 1, v)), hi)
    }
  }

  const onEnd = () => { dragging.current = null }

  return (
    <canvas ref={cvRef} width={220} height={64}
      style={{ display: 'block', width: '100%', borderRadius: 4, cursor: 'ew-resize', border: '1px solid #1e293b' }}
      onMouseDown={onMouseDown} onMouseMove={onMouseMove} onMouseUp={onEnd} onMouseLeave={onEnd}
    />
  )
}

// ─── Export PNG button (reused by all plot components) ────────────────────────

// Use Plotly's own toImage() to generate a complete SVG string (preserving all
// backgrounds, layout, and colors), then post-process for editability:
//   - Strip clipPath defs and clip-path attributes so individual paths are selectable
//   - Replace "Open Sans" (not installed everywhere) with Arial
// Use Plotly's own toImage() for a complete, correct SVG, then post-process
// via string replacement (no DOMParser/XMLSerializer round-trip, which can drop
// text nodes and xlink namespaces used by Plotly for axis titles and legends).
async function downloadCleanSVG(divEl: HTMLDivElement, filename: string, scale = 3) {
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const dataUrl: string = await (Plotly as any).toImage(divEl, { format: 'svg', scale })
  let svg = decodeURIComponent(dataUrl.replace(/^data:image\/svg\+xml,/, ''))

  // Remove clip-path attributes so every path is individually selectable in AI
  svg = svg.replace(/\s+clip-path="url\(#[^)]+\)"/g, '')
  // Remove clipPath definitions (no longer referenced)
  svg = svg.replace(/<clipPath\b[^>]*>[\s\S]*?<\/clipPath>/g, '')
  // Replace Open Sans with Arial to suppress font-not-found warnings in AI
  svg = svg.replace(/Open Sans/gi, 'Arial')

  const blob = new Blob([svg], { type: 'image/svg+xml' })
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url
  a.download = filename + '.svg'
  a.click()
  URL.revokeObjectURL(url)
}

function ExportPNG({ divRef, defaultTitle }: { divRef: React.RefObject<HTMLDivElement | null>; defaultTitle: string }) {
  const [mode, setMode] = useState<'png' | 'svg' | null>(null)
  const [title, setTitle] = useState('')
  const [scale, setScale] = useState(3)

  const open = (fmt: 'png' | 'svg') => { setMode(fmt); setTitle(defaultTitle) }
  const close = () => setMode(null)

  const doDownload = async () => {
    if (!divRef.current || !mode) return
    const filename = title.trim() || defaultTitle
    if (mode === 'png') {
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      ;(Plotly as any).downloadImage(divRef.current, { format: 'png', filename, scale })
    } else {
      await downloadCleanSVG(divRef.current, filename, scale)
    }
    close()
  }

  if (mode !== null) {
    return (
      <div style={{ display: 'flex', gap: 4, alignItems: 'center', padding: '3px 4px', flexWrap: 'wrap' }}>
        <input value={title} onChange={e => setTitle(e.target.value)} autoFocus
          onKeyDown={e => { if (e.key === 'Enter') doDownload(); if (e.key === 'Escape') close() }}
          style={{ flex: 1, minWidth: 80, fontSize: 11, padding: '2px 6px', background: '#0f172a', color: '#e2e8f0', border: '1px solid #475569', borderRadius: 4 }} />
        <span style={{ fontSize: 10, color: '#64748b', flexShrink: 0 }}>.{mode}</span>
        <select value={scale} onChange={e => setScale(Number(e.target.value))}
          style={{ fontSize: 10, padding: '2px 4px', background: '#1e293b', color: '#94a3b8', border: '1px solid #334155', borderRadius: 3, cursor: 'pointer' }}>
          <option value={1}>1×</option>
          <option value={2}>2×</option>
          <option value={3}>3×</option>
          <option value={4}>4×</option>
        </select>
        <button onClick={doDownload}
          style={{ fontSize: 10, padding: '2px 8px', background: '#0ea5e9', color: '#fff', border: 'none', borderRadius: 3, cursor: 'pointer', flexShrink: 0 }}>
          Download
        </button>
        <button onClick={close}
          style={{ fontSize: 10, padding: '2px 6px', background: '#334155', color: '#94a3b8', border: 'none', borderRadius: 3, cursor: 'pointer' }}>
          ✕
        </button>
      </div>
    )
  }

  return (
    <div style={{ display: 'flex', justifyContent: 'flex-end', gap: 4, padding: '1px 4px' }}>
      <button onClick={() => open('png')}
        style={{ fontSize: 10, padding: '2px 8px', background: '#1e293b', color: '#64748b', border: '1px solid #334155', borderRadius: 3, cursor: 'pointer' }}>
        Export PNG
      </button>
      <button onClick={() => open('svg')}
        style={{ fontSize: 10, padding: '2px 8px', background: '#1e293b', color: '#64748b', border: '1px solid #334155', borderRadius: 3, cursor: 'pointer' }}>
        Export SVG
      </button>
    </div>
  )
}

// ─── Export CSV button (reused by both tables) ───────────────────────────────

function ExportCSV({ defaultFilename, buildRowsWide, buildRowsTidy }: {
  defaultFilename: string
  buildRowsWide: () => string[][]
  buildRowsTidy?: () => string[][]
}) {
  const [active, setActive] = useState<'wide' | 'tidy' | null>(null)
  const [filename, setFilename] = useState('')
  if (active !== null) {
    const doDownload = () => {
      const rows = active === 'tidy' && buildRowsTidy ? buildRowsTidy() : buildRowsWide()
      downloadCSV((filename.trim() || defaultFilename) + '.csv', rows)
      setActive(null)
    }
    const close = () => setActive(null)
    return (
      <div style={{ display: 'flex', gap: 4, alignItems: 'center', flexWrap: 'wrap' }}>
        <span style={{ fontSize: 10, color: '#64748b', flexShrink: 0 }}>{active === 'tidy' ? 'Tidy' : 'Wide'}:</span>
        <input value={filename} onChange={e => setFilename(e.target.value)} autoFocus
          onKeyDown={e => { if (e.key === 'Enter') doDownload(); if (e.key === 'Escape') close() }}
          style={{ fontSize: 11, padding: '2px 6px', background: '#0f172a', color: '#e2e8f0', border: '1px solid #475569', borderRadius: 4, width: 160 }} />
        <span style={{ fontSize: 10, color: '#64748b', flexShrink: 0 }}>.csv</span>
        <button onClick={doDownload}
          style={{ fontSize: 10, padding: '2px 8px', background: '#0ea5e9', color: '#fff', border: 'none', borderRadius: 3, cursor: 'pointer', flexShrink: 0 }}>
          Download
        </button>
        <button onClick={close}
          style={{ fontSize: 10, padding: '2px 6px', background: '#334155', color: '#94a3b8', border: 'none', borderRadius: 3, cursor: 'pointer' }}>
          ✕
        </button>
      </div>
    )
  }
  const openFmt = (fmt: 'wide' | 'tidy') => { setFilename(defaultFilename + '_' + fmt); setActive(fmt) }
  return (
    <div style={{ display: 'flex', gap: 4 }}>
      <button onClick={() => openFmt('wide')} style={{ ...btnSmall, fontSize: 10, padding: '2px 8px' }}>
        Export Wide CSV
      </button>
      {buildRowsTidy && (
        <button onClick={() => openFmt('tidy')} style={{ ...btnSmall, fontSize: 10, padding: '2px 8px' }}>
          Export Tidy CSV
        </button>
      )}
    </div>
  )
}

// ─── CSV export ───────────────────────────────────────────────────────────────

function downloadCSV(filename: string, rows: string[][]) {
  const csv = rows.map(row =>
    row.map(cell => {
      const s = String(cell)
      return s.includes(',') || s.includes('"') || s.includes('\n') ? `"${s.replace(/"/g, '""')}"` : s
    }).join(',')
  ).join('\n')
  const blob = new Blob([csv], { type: 'text/csv;charset=utf-8;' })
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a'); a.href = url; a.download = filename; a.click()
  URL.revokeObjectURL(url)
}

// ─── Data table ───────────────────────────────────────────────────────────────

function DataTable({ strips, activeLanes, quantResults, imgFileName }: {
  strips: Strip[]; activeLanes: Lane[]; quantResults: Map<string, QuantResult>; imgFileName: string
}) {
  const experimentName = React.useContext(ExperimentNameContext)
  const lcStrip = strips.find(s => s.isLoadingCtrl)
  const cell: React.CSSProperties = {
    padding: '6px 8px', borderRight: '1px solid #1e293b', textAlign: 'right',
    fontSize: 11, color: '#e2e8f0', whiteSpace: 'nowrap'
  }
  const headBase: React.CSSProperties = {
    padding: '6px 8px', borderRight: '1px solid #1e293b',
    fontSize: 10, color: '#94a3b8', fontWeight: 700,
    textAlign: 'center', background: '#0f172a', whiteSpace: 'nowrap'
  }
  // h1 = lane-number row (top: 0), h2 = label row (top: 26px)
  const h1 = (extra: React.CSSProperties = {}): React.CSSProperties =>
    ({ ...headBase, position: 'sticky', top: 0, zIndex: 2, ...extra })
  const h2 = (extra: React.CSSProperties = {}): React.CSSProperties =>
    ({ ...headBase, position: 'sticky', top: 26, zIndex: 2, ...extra })
  // corner cells are sticky both top and left
  const corner1 = (extra: React.CSSProperties = {}): React.CSSProperties =>
    ({ ...h1(), position: 'sticky', top: 0, left: 0, zIndex: 4, ...extra })
  const corner2 = (extra: React.CSSProperties = {}): React.CSSProperties =>
    ({ ...h2(), position: 'sticky', top: 26, left: 0, zIndex: 4, ...extra })

  const laneUnit = (l: Lane) => l.unit === 'custom' ? l.customUnit : l.unit
  const laneColHeader = (l: Lane, i: number) => {
    const u = laneUnit(l)
    const concStr = l.concentration !== null
      ? (u === 'unit' || u === 'none' ? String(l.concentration) : `${l.concentration} ${u}`)
      : null
    if (l.label && concStr) return `${l.label} ${concStr}`
    return l.label || concStr || `Lane ${i + 1}`
  }
  const buildRowsWide = () => {
    const rows: string[][] = [['Antibody', 'Metric', 'Background', ...activeLanes.map(laneColHeader)]]
    strips.forEach(strip => {
      const qr = quantResults.get(strip.id)
      rows.push([strip.name, 'Raw total intensity',
        qr && qr.bgTotal > 0 ? qr.bgTotal.toFixed(0) : '',
        ...(qr ? qr.rawTotals.map(v => v.toFixed(0)) : activeLanes.map(() => ''))])
      rows.push([strip.name, 'After background sub', '',
        ...(qr ? qr.bgSubValues.map(v => v >= 10 ? v.toFixed(0) : v.toFixed(1)) : activeLanes.map(() => ''))])
      rows.push([strip.name, 'Signal (normalized)', '',
        ...(qr ? qr.signals.map(v => v.toFixed(3)) : activeLanes.map(() => ''))])
    })
    return rows
  }
  const buildRowsTidy = () => {
    const rows: string[][] = [['Antibody', 'Lane', 'Label', 'Concentration', 'Unit', 'Background', 'Raw total intensity', 'After background sub', 'Signal (normalized)']]
    strips.forEach(strip => {
      const qr = quantResults.get(strip.id)
      const bg = qr && qr.bgTotal > 0 ? qr.bgTotal.toFixed(0) : ''
      activeLanes.forEach((lane, i) => {
        rows.push([
          strip.name,
          String(i + 1),
          lane.label,
          lane.concentration !== null ? String(lane.concentration) : '',
          laneUnit(lane),
          bg,
          qr ? qr.rawTotals[i]?.toFixed(0) ?? '' : '',
          qr && qr.bgSubValues[i] !== undefined ? (qr.bgSubValues[i] >= 10 ? qr.bgSubValues[i].toFixed(0) : qr.bgSubValues[i].toFixed(1)) : '',
          qr ? qr.signals[i]?.toFixed(3) ?? '' : '',
        ])
      })
    })
    return rows
  }
  return (
    <div style={{ marginTop: 16, border: '1px solid #334155', borderRadius: 8, paddingBottom: 14 }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', padding: '6px 12px', borderBottom: '1px solid #334155' }}>
        <span style={{ fontSize: 10, fontWeight: 700, color: '#7dd3fc', textTransform: 'uppercase', letterSpacing: '0.07em' }}>Detailed Quantitation</span>
        <ExportCSV defaultFilename={experimentName ? `${experimentName}_quantitated_bands` : `${imgFileName}_quantitated_bands`} buildRowsWide={buildRowsWide} buildRowsTidy={buildRowsTidy} />
      </div>
      <div style={{ overflowX: 'auto', overflowY: 'auto', maxHeight: 200 }}>
        <table style={{ borderCollapse: 'collapse', fontSize: 11, minWidth: '100%' }}>
          <thead>
            {/* Row 1: lane numbers */}
            <tr>
              <th style={corner1({ textAlign: 'left', minWidth: 90, color: '#475569', fontSize: 9 })}></th>
              <th style={h1({ minWidth: 80, color: '#475569', fontSize: 9 })}></th>
              <th style={h1({ minWidth: 70, color: '#475569', fontSize: 9 })}>Bg</th>
              {activeLanes.map((_, i) => (
                <th key={i} style={h1({ minWidth: 70, color: '#64748b' })}>{i + 1}</th>
              ))}
            </tr>
            {/* Row 2: lane labels */}
            <tr>
              <th style={corner2({ textAlign: 'left', minWidth: 90 })}>Antibody</th>
              <th style={h2({ minWidth: 80 })}>Metric</th>
              <th style={h2({ minWidth: 70 })}>Background</th>
              {activeLanes.map((lane, i) => (
                <th key={i} style={h2({ minWidth: 70 })}>
                  {lane.label || `Lane ${i + 1}`}
                  {lane.concentration !== null && (
                    <><br /><span style={{ fontWeight: 400, color: '#64748b' }}>{lane.concentration} {lane.unit}</span></>
                  )}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {strips.map((strip, si) => {
              const qr = quantResults.get(strip.id)
              const rowBg = si % 2 === 0 ? '#1e293b' : '#172033'
              const stickyCell: React.CSSProperties = {
                ...cell, textAlign: 'left', color: strip.color, fontWeight: 700,
                borderRight: `2px solid ${strip.color}`, verticalAlign: 'middle',
                position: 'sticky', left: 0, zIndex: 1, background: rowBg
              }
              return (
                <React.Fragment key={strip.id}>
                  {/* Row 1: raw total intensity */}
                  <tr style={{ background: rowBg }}>
                    <td rowSpan={3} style={stickyCell}>{strip.name}</td>
                    <td style={{ ...cell, color: '#94a3b8', fontSize: 10, textAlign: 'left' }}>Raw total intensity</td>
                    <td style={{ ...cell, color: '#94a3b8' }}>{qr && qr.bgTotal > 0 ? qr.bgTotal.toFixed(0) : '—'}</td>
                    {qr ? qr.rawTotals.map((v, i) => <td key={i} style={cell}>{v.toFixed(0)}</td>)
                      : activeLanes.map((_, i) => <td key={i} style={cell}>—</td>)}
                  </tr>
                  {/* Row 2: background-subtracted values */}
                  <tr style={{ background: rowBg }}>
                    <td style={{ ...cell, color: '#94a3b8', fontSize: 10, textAlign: 'left' }}>After background sub</td>
                    <td style={{ ...cell, color: '#64748b' }}>—</td>
                    {qr ? qr.bgSubValues.map((v, i) => <td key={i} style={{ ...cell, color: '#fcd34d' }}>{v >= 10 ? v.toFixed(0) : v.toFixed(1)}</td>)
                      : activeLanes.map((_, i) => <td key={i} style={cell}>—</td>)}
                  </tr>
                  {/* Row 3: normalized signal */}
                  <tr style={{ background: rowBg }}>
                    <td style={{ ...cell, color: '#94a3b8', fontSize: 10, textAlign: 'left' }}>
                      {lcStrip && !strip.isLoadingCtrl
                        ? <span>Signal <span style={{ color: '#34d399', fontSize: 9 }}>(÷{lcStrip.name}/ctrl)</span></span>
                        : activeLanes.some(l => l.isNormRef)
                          ? 'Signal (normalized)'
                          : <span style={{ color: '#f59e0b' }}>Signal <span style={{ fontSize: 9 }}>(no ctrl lane)</span></span>}
                    </td>
                    <td style={{ ...cell, color: '#64748b' }}>—</td>
                    {qr ? qr.signals.map((v, i) => <td key={i} style={{ ...cell, color: '#86efac' }}>{v.toFixed(3)}</td>)
                      : activeLanes.map((_, i) => <td key={i} style={cell}>—</td>)}
                  </tr>
                </React.Fragment>
              )
            })}
          </tbody>
        </table>
      </div>
    </div>
  )
}

// ─── Simple normalized signals table ─────────────────────────────────────────

function SimpleTable({ strips, activeLanes, quantResults, imgFileName }: {
  strips: Strip[]; activeLanes: Lane[]; quantResults: Map<string, QuantResult>; imgFileName: string
}) {
  const experimentName = React.useContext(ExperimentNameContext)
  const lcStrip = strips.find(s => s.isLoadingCtrl)
  const cell: React.CSSProperties = {
    padding: '7px 10px', borderRight: '1px solid #1e293b', textAlign: 'right',
    fontSize: 11, color: '#86efac', whiteSpace: 'nowrap'
  }
  const headBase: React.CSSProperties = {
    padding: '6px 8px', borderRight: '1px solid #1e293b',
    fontSize: 10, color: '#94a3b8', fontWeight: 700,
    textAlign: 'center', background: '#0f172a', whiteSpace: 'nowrap'
  }
  const h1 = (extra: React.CSSProperties = {}): React.CSSProperties =>
    ({ ...headBase, position: 'sticky', top: 0, zIndex: 2, ...extra })
  const h2 = (extra: React.CSSProperties = {}): React.CSSProperties =>
    ({ ...headBase, position: 'sticky', top: 26, zIndex: 2, ...extra })
  const corner1 = (extra: React.CSSProperties = {}): React.CSSProperties =>
    ({ ...h1(), position: 'sticky', top: 0, left: 0, zIndex: 4, ...extra })
  const corner2 = (extra: React.CSSProperties = {}): React.CSSProperties =>
    ({ ...h2(), position: 'sticky', top: 26, left: 0, zIndex: 4, ...extra })

  const laneUnit = (l: Lane) => l.unit === 'custom' ? l.customUnit : l.unit
  const laneColHeader = (l: Lane, i: number) => {
    const u = laneUnit(l)
    const concStr = l.concentration !== null
      ? (u === 'unit' || u === 'none' ? String(l.concentration) : `${l.concentration} ${u}`)
      : null
    if (l.label && concStr) return `${l.label} ${concStr}`
    return l.label || concStr || `Lane ${i + 1}`
  }
  const buildRowsWide = () => {
    const rows: string[][] = [['Antibody', ...activeLanes.map(laneColHeader)]]
    strips.forEach(strip => {
      const qr = quantResults.get(strip.id)
      rows.push([strip.name, ...(qr ? qr.signals.map(v => v.toFixed(3)) : activeLanes.map(() => ''))])
    })
    return rows
  }
  const buildRowsTidy = () => {
    const rows: string[][] = [['Antibody', 'Lane', 'Label', 'Concentration', 'Unit', 'Signal (normalized)']]
    strips.forEach(strip => {
      const qr = quantResults.get(strip.id)
      activeLanes.forEach((lane, i) => {
        rows.push([
          strip.name,
          String(i + 1),
          lane.label,
          lane.concentration !== null ? String(lane.concentration) : '',
          laneUnit(lane),
          qr ? qr.signals[i]?.toFixed(3) ?? '' : '',
        ])
      })
    })
    return rows
  }
  return (
    <div style={{ marginTop: 20, border: '1px solid #334155', borderRadius: 8, paddingBottom: 14 }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', padding: '6px 12px', borderBottom: '1px solid #334155' }}>
        <span style={{ fontSize: 10, fontWeight: 700, color: '#7dd3fc', textTransform: 'uppercase', letterSpacing: '0.07em' }}>
          Normalized Signals
          {lcStrip
            ? <span style={{ fontSize: 9, color: '#34d399', textTransform: 'none', fontWeight: 400, marginLeft: 6 }}>÷ {lcStrip.name} (loading ctrl)</span>
            : !activeLanes.some(l => l.isNormRef) && <span style={{ fontSize: 9, color: '#f59e0b', textTransform: 'none', fontWeight: 400, marginLeft: 6 }}>(no ctrl lane — showing raw intensities)</span>}
        </span>
        <ExportCSV defaultFilename={experimentName ? `${experimentName}_quantitated_bands_normalized` : `${imgFileName}_quantitated_bands_normalized`} buildRowsWide={buildRowsWide} buildRowsTidy={buildRowsTidy} />
      </div>
      <div style={{ overflowX: 'auto', overflowY: 'auto', maxHeight: 160 }}>
        <table style={{ borderCollapse: 'collapse', fontSize: 11, minWidth: '100%' }}>
          <thead>
            {/* Row 1: lane numbers */}
            <tr>
              <th style={corner1({ textAlign: 'left', minWidth: 90, color: '#475569', fontSize: 9 })}></th>
              {activeLanes.map((_, i) => (
                <th key={i} style={h1({ minWidth: 70, color: '#64748b' })}>{i + 1}</th>
              ))}
            </tr>
            {/* Row 2: lane labels */}
            <tr>
              <th style={corner2({ textAlign: 'left', minWidth: 90 })}>Antibody</th>
              {activeLanes.map((lane, i) => (
                <th key={i} style={h2({ minWidth: 70 })}>
                  {lane.label || `Lane ${i + 1}`}
                  {lane.concentration !== null && (
                    <><br /><span style={{ fontWeight: 400, color: '#64748b' }}>{lane.concentration} {lane.unit}</span></>
                  )}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {strips.map((strip, si) => {
              const rowBg = si % 2 === 0 ? '#1e293b' : '#172033'
              const qr = quantResults.get(strip.id)
              return (
                <tr key={strip.id} style={{ background: rowBg }}>
                  <td style={{
                    ...cell, textAlign: 'left', color: strip.color, fontWeight: 700,
                    borderRight: `2px solid ${strip.color}`,
                    position: 'sticky', left: 0, zIndex: 1, background: rowBg
                  }}>
                    {strip.name}
                  </td>
                  {qr ? qr.signals.map((v, i) => (
                    <td key={i} style={cell}>{v.toFixed(3)}</td>
                  )) : activeLanes.map((_, i) => <td key={i} style={cell}>—</td>)}
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
    </div>
  )
}

function SideSection({ title, children, collapsible, defaultCollapsed, optional, forceCollapsed }: { title: React.ReactNode; children: React.ReactNode; collapsible?: boolean; defaultCollapsed?: boolean; optional?: boolean; forceCollapsed?: boolean }) {
  const [collapsed, setCollapsed] = useState(defaultCollapsed ?? false)
  const prevForce = React.useRef(false)
  React.useEffect(() => {
    if (forceCollapsed && !prevForce.current) setCollapsed(true)
    if (!forceCollapsed && prevForce.current) setCollapsed(false)
    prevForce.current = forceCollapsed ?? false
  }, [forceCollapsed])
  return (
    <div style={{ background: '#1e293b', borderRadius: 8, padding: '12px 14px', border: '1px solid #334155' }}>
      <div
        onClick={collapsible ? () => setCollapsed(c => !c) : undefined}
        style={{ cursor: collapsible ? 'pointer' : 'default', userSelect: 'none', marginBottom: collapsed ? 0 : 8 }}>
        <div style={{ fontSize: 10, fontWeight: 700, color: '#7dd3fc', textTransform: 'uppercase', letterSpacing: '0.07em', display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
          {title}
          {collapsible && <span style={{ fontSize: 11, color: '#475569' }}>{collapsed ? '▶' : '▼'}</span>}
        </div>
        {optional && <div style={{ fontSize: 10, fontWeight: 400, color: '#475569', marginTop: 2 }}>(optional)</div>}
      </div>
      {!collapsed && children}
    </div>
  )
}

const inputStyle: React.CSSProperties = { background: '#0f172a', border: '1px solid #475569', borderRadius: 5, color: '#e2e8f0', padding: '4px 7px', fontSize: 12, outline: 'none' }
const btnPrimary: React.CSSProperties = { background: '#0c4a6e', color: '#bae6fd', border: 'none', borderRadius: 5, padding: '6px 12px', fontSize: 12, cursor: 'pointer', fontWeight: 600 }
const btnSmall: React.CSSProperties = { background: '#334155', color: '#e2e8f0', border: 'none', borderRadius: 4, padding: '3px 8px', fontSize: 11, cursor: 'pointer' }

// ─── Step guide component ─────────────────────────────────────────────────────
// To disable all step guidance: set STEP_GUIDE_ENABLED = false at the top of the file.

function StepGuide({ step, imgSrc, roi, strips, lanes, allApproved }: {
  step: Step; imgSrc: string | null; roi: ROI | null
  strips: Strip[]; lanes: Lane[]; allApproved: boolean
}) {
  if (!STEP_GUIDE_ENABLED) return null

  const stepTitles: Record<Step, string> = {
    1: 'Load Image & ROI',
    2: 'Designate Antibodies/Proteins',
    3: 'Label Lanes & Quantitate',
  }

  let hint = ''
  if (step === 1) {
    if (!imgSrc)      hint = 'Enter an experiment name in the toolbar above, then load your blot image below.'
    else if (!roi)    hint = 'Drag on the canvas to draw a rectangle around your region of interest.'
    else              hint = '✓ ROI set. If your image is large, consider using "Crop image to ROI" in the Draw ROI section. When ready, click the "Next: Antibodies/Proteins" button below.'
  } else if (step === 2) {
    const approved = strips.filter(s => s.approved).length
    if (strips.length === 0)            hint = 'Enter antibody/protein names below (one per line), then click Draw Strips.'
    else if (approved === 0)            hint = 'Resize and position each strip on the canvas to match your bands, then approve each one.'
    else if (approved < strips.length)  hint = `${approved} of ${strips.length} strips approved — approve the remaining strips.`
    else                                hint = '✓ All strips approved — click the "Next: Lanes" button below to continue.'
  } else {
    const activeLaneCount = lanes.filter(l => !l.deleted).length
    if (activeLaneCount === 0)  hint = 'Add your sample lanes using the buttons below.'
    else if (!allApproved)      hint = 'Detect bands on each strip and adjust the boxes on the canvas. Optionally, set a background subtraction box per strip (recommended for accuracy). Then approve each strip.'
    else                        hint = '✓ All done — view your results in the plots and tables on the right. Also consider enabling background subtraction in the section below.'
  }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
      <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
        <span style={{
          background: '#0ea5e9', color: '#fff', borderRadius: '50%',
          width: 20, height: 20, display: 'flex', alignItems: 'center', justifyContent: 'center',
          fontSize: 11, fontWeight: 700, flexShrink: 0,
        }}>{step}</span>
        <span style={{ fontSize: 12, fontWeight: 700, color: '#e2e8f0' }}>{stepTitles[step]}</span>
      </div>
      <div style={{
        padding: '8px 10px', background: '#0c2240', border: '1px solid #1e4070',
        borderRadius: 6, fontSize: 11, color: '#7dd3fc', lineHeight: 1.5,
      }}>
        {hint}
      </div>
    </div>
  )
}
