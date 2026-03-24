import React, {
  useState, useRef, useEffect, useCallback, useMemo
} from 'react'
import Plotly from 'plotly.js'
import UTIF from 'utif'

// ─── Types ────────────────────────────────────────────────────────────────────

type ConcentrationUnit = 'unit' | 'none' | 'nM' | 'uM' | 'mM' | 'mg/mL' | 'ug/mL' | 'ng/mL' | '%' | 'x' | 'min' | 'hr' | 'custom'
type FitType = '4pl' | '3pl' | 'linear' | 'log-linear'
type ChannelMode = 'avg' | 'lum' | 'r' | 'g' | 'b'

interface Lane {
  id: string; label: string; concentration: number | null
  unit: ConcentrationUnit; customUnit: string
  isNormRef: boolean; normGroup: number   // which ctrl group (1,2,...) this lane normalizes to
  active: boolean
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
  return arr.map((_, i) => {
    let s = 0, n = 0
    for (let j = Math.max(0, i - win); j <= Math.min(arr.length - 1, i + win); j++) {
      s += arr[j]; n++
    }
    return s / n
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

  let leftCol = 0, rightCol = cols - 1, centerX = x0 + cols / 2
  if (hMax > 4) {
    let peakCol = 0
    for (let i = 0; i < hSmooth.length; i++) {
      if (hSmooth[i] > hSmooth[peakCol]) peakCol = i
    }
    const hThresh = hMax * 0.5
    leftCol = peakCol; rightCol = peakCol
    while (leftCol > 0 && hSmooth[leftCol] > hThresh) leftCol--
    while (rightCol < cols - 1 && hSmooth[rightCol] > hThresh) rightCol++
    centerX = x0 + (leftCol + rightCol) / 2
  }

  return { centerY, bandH, centerX, bandW: Math.max(4, rightCol - leftCol) }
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
      const loPerc = sorted[Math.max(0, Math.floor(pixCount * 0.005))]
      const hiPerc = sorted[Math.min(pixCount - 1, Math.floor(pixCount * 0.995))]
      const scale = 255 / (hiPerc - loPerc || 1e-6)
      const offCanvas = document.createElement('canvas')
      offCanvas.width = w; offCanvas.height = h
      const ctx2d = offCanvas.getContext('2d')!
      const imageData = ctx2d.createImageData(w, h)
      for (let i = 0; i < pixCount; i++) {
        const vR = Math.max(0, Math.min(255, (r_ch[i] - loPerc) * scale)) | 0
        const base = i * 4
        imageData.data[base] = vR
        imageData.data[base + 1] = spp > 1 ? (Math.max(0, Math.min(255, (g_ch[i] - loPerc) * scale)) | 0) : vR
        imageData.data[base + 2] = spp > 1 ? (Math.max(0, Math.min(255, (b_ch[i] - loPerc) * scale)) | 0) : vR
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

  // PNG / JPG — wrap img.onload in a Promise
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(file)
    const img = new Image()
    img.onload = () => {
      const w = img.naturalWidth, h = img.naturalHeight
      const offCanvas = document.createElement('canvas')
      offCanvas.width = w; offCanvas.height = h
      const ctx = offCanvas.getContext('2d')!
      ctx.drawImage(img, 0, 0)
      const data = ctx.getImageData(0, 0, w, h).data
      const r_ch = new Float32Array(w * h)
      const g_ch = new Float32Array(w * h)
      const b_ch = new Float32Array(w * h)
      for (let i = 0; i < w * h; i++) {
        r_ch[i] = data[i * 4] / 255
        g_ch[i] = data[i * 4 + 1] / 255
        b_ch[i] = data[i * 4 + 2] / 255
      }
      const r_sorted = Float32Array.from(r_ch).sort()
      resolve([{
        id: uid(),
        fileName: baseName,
        imgSrc: url,
        loadedImg: img,
        rawChannelR: r_ch, rawChannelG: g_ch, rawChannelB: b_ch,
        rawPixelW: w, rawPixelH: h,
        bitDepth: 8, isColorImage: true,
        medianBrightness: r_sorted[Math.floor(w * h * 0.5)],
      }])
    }
    img.onerror = () => reject(new Error('Could not load image — is it a valid PNG/JPG?'))
    img.src = url
  })
}

// Recomputes all image canvases using a shared normalization range so that
// relative brightness differences between exposures are preserved in the display.
// Raw channel data (0-1 float) is unchanged — only loadedImg and imgSrc are updated.
// Single-image stacks are returned unchanged (per-image normalization is fine there).
function renormalizeForStack(images: StackImage[]): StackImage[] {
  if (images.length <= 1) return images
  // Find global lo/hi: min of per-image 0.5% lows, max of per-image 99.5% highs
  let globalLo = Infinity, globalHi = -Infinity
  for (const si of images) {
    const pixCount = si.rawPixelW * si.rawPixelH
    const sorted = Float32Array.from(si.rawChannelR).sort()
    const lo = sorted[Math.max(0, Math.floor(pixCount * 0.005))]
    const hi = sorted[Math.min(pixCount - 1, Math.floor(pixCount * 0.995))]
    if (lo < globalLo) globalLo = lo
    if (hi > globalHi) globalHi = hi
  }
  const globalScale = 255 / (globalHi - globalLo || 1e-6)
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
      const vR = Math.max(0, Math.min(255, (r_ch[i] - globalLo) * globalScale)) | 0
      const base = i * 4
      imageData.data[base] = vR
      imageData.data[base + 1] = spp > 1 ? (Math.max(0, Math.min(255, (g_ch[i] - globalLo) * globalScale)) | 0) : vR
      imageData.data[base + 2] = spp > 1 ? (Math.max(0, Math.min(255, (b_ch[i] - globalLo) * globalScale)) | 0) : vR
      imageData.data[base + 3] = 255
    }
    ctx2d.putImageData(imageData, 0, 0)
    return { ...si, loadedImg: offCanvas, imgSrc: offCanvas.toDataURL() }
  })
}

// ─── App ──────────────────────────────────────────────────────────────────────

type Step = 1 | 2 | 3

export default function App() {

  const [imgSrc, setImgSrc] = useState<string | null>(null)
  const [imgFileName, setImgFileName] = useState('untitled')
  const [imgW, setImgW] = useState(0)
  const [imgH, setImgH] = useState(0)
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
  const loadedImgRef = useRef<HTMLImageElement | HTMLCanvasElement | null>(null)
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const containerRef = useRef<HTMLDivElement>(null)
  const [canvasDisplayW, setCanvasDisplayW] = useState(800)

  const [step, setStep] = useState<Step>(1)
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
  const [detecting, setDetecting] = useState(false)
  const [bandPadding, setBandPadding] = useState(18)
  const [brightness, setBrightness] = useState(100)
  const [contrast, setContrast] = useState(100)
  const [invertDisplay, setInvertDisplay] = useState(false)
  const [viewOriginal, setViewOriginal] = useState(false)
  const [showSaturation, setShowSaturation] = useState(false)
  const [adjustedImgVersion, setAdjustedImgVersion] = useState(0)
  const [useBgSubtract, setUseBgSubtract] = useState(false)
  const [showDoseResponse, setShowDoseResponse] = useState(false)
  const [plotType, setPlotType] = useState<'scatter' | 'bar'>('scatter')
  const [fitType, setFitType] = useState<FitType>('4pl')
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

  // Keep seriesList in sync with the number of ctrl groups in lanes.
  // Names the user has already typed are preserved; only length is adjusted.
  useEffect(() => {
    const ctrlCount = lanes.filter(l => l.isNormRef).length
    setSeriesList(prev => {
      if (prev.length === ctrlCount) return prev
      const next = [...prev]
      while (next.length < ctrlCount) next.push({ id: uid(), name: `Series ${next.length + 1}` })
      next.length = ctrlCount
      return next
    })
  }, [lanes])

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

  const canvasDisplayH = useMemo(() => {
    if (!imgW || !imgH) return 500
    return Math.round(canvasDisplayW * imgH / imgW)
  }, [canvasDisplayW, imgW, imgH])
  cdWRef.current = canvasDisplayW
  cdHRef.current = canvasDisplayH

  useEffect(() => {
    const measure = () => {
      if (containerRef.current) {
        const w = containerRef.current.clientWidth - 2
        if (w > 200) setCanvasDisplayW(w)
      }
    }
    measure()
    const ro = new ResizeObserver(measure)
    if (containerRef.current) ro.observe(containerRef.current)
    return () => ro.disconnect()
  }, [])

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
    setRoi(null); setStrips([]); setLanes([]); setStep(1)
    setBrightness(100); setContrast(100)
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

  // Upload handler — supports selecting multiple files at once (loaded as a stack).
  const handleUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    // Convert FileList to Array BEFORE clearing the input — clearing the input
    // mutates the live FileList object in place, so files would become empty otherwise.
    const fileArr = Array.from(e.target.files ?? [])
    e.target.value = ''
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
      setUploadError(err instanceof Error ? err.message : String(err))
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

      setStrips(prev => prev.map(strip => {
        const numLanes = currentLanes.length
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

        const newCenters: (BandCenter | null)[] = strip.bandCenters.map((existing, gi) => {
          if (!currentLanes[gi]?.active) return existing
          const res = results[gi]
          const prevRot = existing?.rotation ?? 0
          if (res) return { cx: res.centerX, cy: res.centerY, rotation: prevRot }
          const laneCX = leftEdge + (gi + 0.5) * laneW
          return { cx: laneCX, cy: medianY, rotation: prevRot }
        })

        // Position bgBox at the center of the strip
        const bgBox = { cx: r.x + r.w / 2, cy: strip.yCenter }
        return { ...strip, boxW: proposedW, boxH: proposedH, approved: false, bandCenters: newCenters, bgBox }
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
    setStrips(prev => prev.map(strip => {
      if (strip.bgBox) return strip
      return { ...strip, bgBox: { cx: roi.x + roi.w / 2, cy: strip.yCenter } }
    }))
  }, [useBgSubtract]) // eslint-disable-line react-hooks/exhaustive-deps

  const allApproved = strips.length > 0 && strips.every(s => s.approved)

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
    if (invertDisplay || effectiveB !== 100 || effectiveC !== 100) {
      const imageData = ctx.getImageData(0, 0, canvasDisplayW, canvasDisplayH)
      const d = imageData.data
      const bFactor = effectiveB / 100
      const cFactor = effectiveC / 100
      for (let i = 0; i < d.length; i += 4) {
        let r = d[i], g = d[i + 1], b = d[i + 2]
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
  }, [imgSrc, currentStackIdx, canvasDisplayW, canvasDisplayH, brightness, contrast, invertDisplay, viewOriginal])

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
      const { cx: roiRx } = toCanvas(roi.x, 0)

      strips.forEach(strip => {
        const { cx: rx } = toCanvas(roi.x + strip.xOffset + strip.xTrimL, 0)
        const { cx: rw } = toCanvas(roi.w - strip.xTrimL - strip.xTrimR, 0)
        const { cy: top } = toCanvas(0, strip.yCenter - strip.height / 2)
        const { cy: bot } = toCanvas(0, strip.yCenter + strip.height / 2)
        const h = bot - top
        const isActive = strip.id === activeStripId

        ctx.save()
        ctx.fillStyle = strip.color + (isActive ? '22' : '0e')
        ctx.fillRect(rx, top, rw, h)
        ctx.strokeStyle = strip.color + (isActive ? 'ff' : '88')
        ctx.lineWidth = isActive ? 1.5 : 0.75
        ctx.setLineDash(isActive ? [] : [4, 4])
        ctx.strokeRect(rx, top, rw, h)
        ctx.setLineDash([])

        if (isActive) {
          const hndW = Math.min(50, rw * 0.25), hndX = rx + rw / 2 - hndW / 2
          const hndH = Math.min(30, h * 0.3), hndY = top + h / 2 - hndH / 2
          ctx.fillStyle = strip.color
          ctx.fillRect(hndX, top - 4, hndW, 7)       // top handle
          ctx.fillRect(hndX, bot - 3, hndW, 7)       // bottom handle
          ctx.fillRect(rx - 4, hndY, 7, hndH)        // left handle
          ctx.fillRect(rx + rw - 3, hndY, 7, hndH)   // right handle
        }

        ctx.font = `${isActive ? 'bold' : 'normal'} 12px sans-serif`
        const tw = ctx.measureText(strip.name).width
        const lx = roiRx - tw - 14, midY = top + h / 2
        ctx.fillStyle = isActive ? strip.color : strip.color + 'aa'
        ctx.fillRect(lx - 4, midY - 10, tw + 10, 20)
        ctx.fillStyle = isActive ? '#fff' : '#000'
        ctx.fillText(strip.name, lx, midY + 4)
        ctx.restore()
      })
    }

    if (roi && strips.length > 0 && step >= 3) {
      const numLanes = lanes.length
      if (numLanes > 0) {
        strips.forEach(strip => {
          for (let gi = 0; gi < numLanes; gi++) {
            if (!lanes[gi]?.active) continue
            const info = getBandInfo(strip, gi, roi)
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

    // Background boxes — use strip's own color
    if (step >= 3) {
      strips.forEach(strip => {
        const b = strip.bgBox; if (!b) return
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
  }, [imgSrc, canvasDisplayW, canvasDisplayH, roi, strips, drag, step, lanes, activeStripId, selectedBand, selectedBgStrip, toCanvas, showSaturation, adjustedImgVersion])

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
          if (Math.abs(ix - rightEdge) <= edgeZoneX) return { id: s.id, part: 'right' }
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
    if (stepRef.current !== 3) return null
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
        setStrips(prev => prev.map(s => s.id === d.id
          ? { ...s, yCenter: d.origYCenter + (iy - d.startIY), xOffset: d.origXOffset + (ix - d.startIX) } : s))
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
        setStrips(prev => prev.map(s => {
          if (s.id !== d.stripId) return s
          const centers = [...s.bandCenters]
          const bc = centers[d.gi]
          centers[d.gi] = { cx: d.origCX + ddx, cy: d.origCY + ddy, rotation: bc?.rotation ?? 0 }
          return { ...s, bandCenters: centers }
        }))
      } else if (d.type === 'band-resize') {
        const dw = ix - d.startIX, dh = iy - d.startIY
        setStrips(prev => prev.map(s => s.id !== d.stripId ? s
          : { ...s, boxW: Math.max(4, d.origW + dw), boxH: Math.max(4, d.origH + dh), approved: false }))
      } else if (d.type === 'band-rotate') {
        const currentAngle = Math.atan2(iy - d.bcy, ix - d.bcx) * 180 / Math.PI
        const delta = currentAngle - d.startMouseAngle
        const newRot = (d.origRotation + delta + 360) % 360
        setStrips(prev => prev.map(s => {
          if (s.id !== d.stripId) return s
          const centers = [...s.bandCenters]
          const bc = centers[d.gi]
          if (bc) centers[d.gi] = { ...bc, rotation: newRot }
          return { ...s, bandCenters: centers }
        }))
      } else if (d.type === 'bg-move') {
        const ddx = ix - d.startIX, ddy = iy - d.startIY
        setStrips(prev => prev.map(s => s.id !== d.stripId ? s
          : { ...s, bgBox: { cx: d.origCX + ddx, cy: d.origCY + ddy } }))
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
        const s = stripsRef.current.find(s => s.id === hit.id)!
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
        const s = stripsRef.current.find(st => st.id === bgHit)!
        setDrag({ type: 'bg-move', stripId: bgHit, startIX: ix, startIY: iy, origCX: s.bgBox!.cx, origCY: s.bgBox!.cy })
        return
      }
      if (hitRotationHandle(ix, iy)) {
        const sel = selectedBandRef.current!
        const s = stripsRef.current.find(st => st.id === sel.stripId)!
        const bc = s.bandCenters[sel.gi]!
        setDrag({ type: 'band-rotate', stripId: sel.stripId, gi: sel.gi, bcx: bc.cx, bcy: bc.cy, startMouseAngle: Math.atan2(iy - bc.cy, ix - bc.cx) * 180 / Math.PI, origRotation: bc.rotation })
        return
      }
      if (hitResizeHandle(ix, iy)) {
        const sel = selectedBandRef.current!
        const s = stripsRef.current.find(st => st.id === sel.stripId)!
        setDrag({ type: 'band-resize', stripId: sel.stripId, startIX: ix, startIY: iy, origW: s.boxW, origH: s.boxH })
        return
      }
      const bHit = hitBand(ix, iy)
      if (bHit) {
        setSelectedBand(bHit); setSelectedBgStrip(null)
        const s = stripsRef.current.find(st => st.id === bHit.stripId)!
        const r = roiRef.current!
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
        updated.forEach((l, i) => { if (l.isNormRef) ctrlIdxs.push(i) })
        updated = updated.map((l, i) => {
          if (l.isNormRef) return l
          const preceding = ctrlIdxs.filter(ci => ci <= i)
          const ctrlPos = preceding.length > 0 ? preceding[preceding.length - 1] : ctrlIdxs[0]
          const groupNum = ctrlPos !== undefined ? ctrlIdxs.indexOf(ctrlPos) + 1 : 1
          return { ...l, normGroup: groupNum }
        })
      }
      return updated
    })
  }

  const removeLane = (id: string) => setLanes(prev => prev.filter(l => l.id !== id))

  const [reorderMode, setReorderMode] = useState(false)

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
      .filter(l => l.active)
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
      .filter(l => l.active)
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
    .filter(l => l.active)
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
      version: 1, imgDataUrl, imgFileName, bitDepth, isColorImage,
      rawPixelW, rawPixelH, roi, strips, lanes,
      step, channelMode, invertSignal, invertDisplay, brightness, contrast,
      bandPadding, useBgSubtract, fitType, plotType, showDoseResponse,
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
        img.onload = () => {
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
          setBitDepth(data.bitDepth ?? 8)
          setIsColorImage(data.isColorImage ?? true)
          setChannelMode(data.channelMode ?? 'avg')
          setInvertSignal(data.invertSignal ?? true)
          setInvertDisplay(data.invertDisplay ?? false)
          setBrightness(data.brightness ?? 100)
          setContrast(data.contrast ?? 100)
          setBandPadding(data.bandPadding ?? 18)
          setUseBgSubtract(data.useBgSubtract ?? false)
          setFitType(data.fitType ?? '4pl')
          setPlotType(data.plotType ?? 'scatter')
          setShowDoseResponse(data.showDoseResponse ?? false)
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
        }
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
    <div style={{ minHeight: '100vh', background: '#0f172a', color: '#e2e8f0', fontFamily: 'system-ui, sans-serif', display: 'flex', flexDirection: 'column' }}>

      {saveModalOpen && (
        <div onClick={() => setSaveModalOpen(false)} style={{ position: 'fixed', inset: 0, background: 'rgba(0,0,0,0.6)', zIndex: 1000, display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
          <div onClick={e => e.stopPropagation()} style={{ background: '#1e293b', border: '1px solid #334155', borderRadius: 10, padding: '24px 28px', width: 360, color: '#e2e8f0' }}>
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
          <div onClick={e => e.stopPropagation()} style={{ background: '#1e293b', border: '1px solid #334155', borderRadius: 10, padding: '28px 32px', maxWidth: 680, width: '90%', maxHeight: '85vh', overflowY: 'auto', color: '#e2e8f0', fontSize: 13, lineHeight: 1.7 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', marginBottom: 18 }}>
              <span style={{ fontSize: 16, fontWeight: 700, color: '#38bdf8' }}>DMS Western Blot Analyzer</span>
              <button onClick={() => setShowInstructions(false)} style={{ background: 'none', border: 'none', color: '#64748b', fontSize: 18, cursor: 'pointer', lineHeight: 1 }}>✕</button>
            </div>

            <p style={{ color: '#94a3b8', marginTop: 0 }}>Quantify band intensities from western blot images and generate normalized signal data for downstream analysis. The app supports <b style={{ color: '#94a3b8' }}>multiple antibodies in a single image</b> — you define a Region of Interest (ROI) that frames all the bands you want to analyze, then divide it into horizontal <b style={{ color: '#94a3b8' }}>strips</b>, one per antibody. Each strip is independently quantitated, background-subtracted, and normalized. Lanes run vertically and correspond to your sample columns. Once set up, the workflow produces per-lane, per-antibody signal intensities normalized to a control lane of your choice. The built-in plot panel provides a quick preview of your results — useful for checking that your quantitation looks correct and catching errors before exporting your data — but is not intended for publication-quality figures.</p>

            <p style={{ fontWeight: 600, color: '#7dd3fc', marginBottom: 4 }}>Supported image formats</p>
            <p style={{ marginTop: 0 }}>PNG, JPG, and TIFF (including 16-bit grayscale). For multi-channel color images, you can select which channel (R/G/B) or a grayscale composite to use for quantitation.</p>

            <p style={{ fontWeight: 600, color: '#7dd3fc', marginBottom: 4, marginTop: 16 }}>Image stacks — multiple exposures of the same blot</p>
            <p style={{ marginTop: 0 }}>When the same blot is imaged at multiple exposure times — short for bright bands, long for faint ones — you can load all images together as a <b>stack</b> and analyze them in a single session. To load a stack, drag and drop or select multiple files at once. Multi-page TIFFs are automatically split into one image per page. All images in a stack must have the same pixel dimensions.</p>
            <p>Once a stack is loaded, an image browser bar appears above the canvas showing <b>Image N of M</b> with ‹/› buttons to navigate. The ROI, strip definitions, lane assignments, and band boxes are shared across all images — you set them up once on any image and they apply to the whole stack.</p>
            <p>Images in a stack are displayed using a <b>shared brightness scale</b> so relative exposure differences are preserved — a 15-second exposure will look fainter than a 35-second exposure of the same blot.</p>
            <p>In Step 3, a <b>Stack Selection</b> section appears. Use the dropdown next to each strip to choose which image to use for that strip's quantitation. This lets you assign the short exposure to strips with bright bands and the long exposure to strips with faint bands. Once at least one strip has been assigned and all strips are approved, an <b>Export Curated CSV</b> button appears. The exported file includes a <b>Source Image</b> column identifying which exposure each measurement came from.</p>
            <p style={{ color: '#94a3b8', fontSize: 12 }}><b>Note:</b> Stack settings are not saved in .wba files. On reload, the stack is cleared and the analysis resumes in single-image mode using the image that was active when you saved.</p>

            <p style={{ fontWeight: 700, color: '#e2e8f0', marginBottom: 2, marginTop: 16 }}>Step 1 — Upload your image</p>
            <p style={{ marginTop: 0 }}>Drag and drop or click to upload your blot image. Use the brightness and contrast sliders to improve visibility. Toggle <b>Invert</b> to flip the image if your bands appear dark-on-light. These display adjustments do not affect quantitation. Use the <b>A/B</b> button to compare the adjusted view against the original.</p>

            <p style={{ fontWeight: 700, color: '#e2e8f0', marginBottom: 2, marginTop: 20 }}>Step 2 — Draw the ROI</p>
            <p style={{ marginTop: 0 }}>Click and drag on the image to define a Region of Interest (ROI) that spans all the lanes and strips you want to analyze. Resize it by dragging any edge.</p>
            <p>If your original image is very large and unwieldy, you can use the <b>Crop image to ROI</b> button to permanently trim the image to just the ROI. This makes the canvas smaller and easier to work with. The crop option is only available before you add any antibody strips — once strips are defined, the button disappears. Cropping is irreversible within a session; to restore the original image you must reload it. When drawing the ROI before cropping, leave a margin of empty blot space around the bands — you will need room outside the strip boundaries to place background subtraction boxes later.</p>

            <p style={{ fontWeight: 700, color: '#e2e8f0', marginBottom: 2, marginTop: 20 }}>Step 3 — Define strips and lanes</p>
            <p style={{ marginTop: 0 }}><b>Strips</b> correspond to antibodies (one per horizontal band in the blot). Enter one antibody name per line, then click <b>Generate Strips</b> to divide the ROI into horizontal strips. Drag strips to reposition them; drag their edges to resize.</p>
            <p><b>Lanes</b> correspond to sample columns. Add lanes and assign each a label and optionally a concentration or time point. Mark one lane per group as <b>Ctrl</b> — the signal in every other lane will be divided by the ctrl lane's signal, yielding a normalized ratio. A ctrl lane always reports a value of 1.0. You can have multiple control groups if you have two independent experiments or time courses side by side on the same blot — designate one ctrl lane per group and each non-ctrl lane is normalized to the nearest ctrl.</p>
            <p>When multiple ctrl groups are defined, a <b>Series names</b> panel appears below the lane list. Each series corresponds to one ctrl group. Give each a meaningful name (e.g., "Vehicle", "Treatment A") — these labels appear in the plot legend when you use the <b>Separate ctrl groups</b> option in the plot panel.</p>
            <p>Lanes are listed in physical left-to-right order by default. If your samples were run in a non-logical order on the gel (for example, a dose series that does not run low-to-high from left to right), use the <b>Reorder lanes</b> button to assign a custom display order. Each lane gets an editable number; changing a number immediately re-sorts the lane list, the quantitation table, and bar charts to reflect your chosen order. If you enter a number already used by another lane, that lane's number is cleared and must be reassigned. Use <b>Reset order</b> to return to physical left-to-right order at any time.</p>
            <p><b>Important:</b> Lane reordering affects the data table and bar charts only. It has no effect on scatter plots. In scatter plots, each point is positioned on the x-axis by its assigned concentration or time value — not by its lane position — so a dose-response curve will always display correctly regardless of the physical order samples were run on the gel. If a lane has no concentration or time value assigned, scatter plot points fall back to being labeled by lane name.</p>

            <p style={{ fontWeight: 700, color: '#e2e8f0', marginBottom: 2, marginTop: 20 }}>Step 4 — Detect and approve bands</p>
            <p style={{ marginTop: 0 }}>Click <b>Detect Bands</b> to automatically locate band centers within each strip/lane intersection. The app measures the width and height of each band's signal profile and sizes the box accordingly, then adds a fixed amount of padding on each side (18% per side) to ensure the full band is captured. A separate <b>background box</b> can be placed on each strip by clicking in a signal-free region of the blot — this is used for local background subtraction.</p>
            <p style={{ color: '#fbbf24', fontWeight: 600 }}>Automatic detection is a starting point, not a final result. The app will often mis-size or mis-position boxes, so you should always inspect and manually adjust each box before approving a strip. Do not skip this step — poorly placed boxes will produce inaccurate quantitation.</p>
            <p>A few important things to know about band boxes:</p>
            <ul style={{ marginTop: 0, paddingLeft: 20 }}>
              <li><b>All band boxes within a strip are the same size</b>, including the background box for that strip. Resizing one box resizes all of them together. Different strips can have independently sized boxes, so each antibody can be tuned separately.</li>
              <li><b>To resize a box</b>, hover over it and drag any of its four edges inward or outward.</li>
              <li><b>To move a box</b>, drag it by its center to reposition it over the band.</li>
              <li><b>To rotate a box</b>, use the rotate handle that appears when hovering over a band box. This is especially useful when a band runs slightly diagonal — rotating the box to match the tilt gives a better fit and more accurate signal capture.</li>
            </ul>
            <p>Each strip has two optional designations accessible via checkboxes in the approval panel:</p>
            <ul style={{ marginTop: 0, paddingLeft: 20 }}>
              <li><b>Loading ctrl</b> — mark this strip as a loading control (e.g., total protein, actin, GAPDH). Its per-lane intensities will divide every other strip's intensities lane-by-lane before normalization to the ctrl lane, correcting for unequal sample loading. Only one strip can be the loading control at a time.</li>
              <li><b>Neg ctrl</b> — marks this strip as a negative control. It is still quantitated normally and appears in the data table, but in scatter plots it is shown as a dotted line with no curve fit or EC50 calculated.</li>
            </ul>
            <p>Once you are satisfied with the band and background box placement for a strip, click <b>Approve</b> on that strip. Repeat for all strips. Quantitation tables and plots become available once all strips are approved.</p>

            <p style={{ fontWeight: 700, color: '#e2e8f0', marginBottom: 2, marginTop: 20 }}>Step 5 — View plots and export data</p>
            <p style={{ marginTop: 0 }}>Switch to the <b>Plot Preview</b> panel on the right. Choose between <b>Scatter</b> (normalized signal vs. concentration/time) and <b>Bar</b> (signal per lane). Options include connecting points with lines, dose-response curve fitting with EC50, overlapping multiple antibodies on a single plot, and separating multiple control groups into individual plots. Export individual plots as PNG using the <b>Export PNG</b> button below each plot.</p>
            <p>Below the plots, use <b>Export CSV</b> to download quantitation data for all strips. If you are working with an image stack and have assigned source images to strips via the Stack Selection panel, an additional <b>Export Curated CSV</b> button appears — this exports only the strip-image pairings you selected, with a Source Image column identifying the exposure used for each strip.</p>
            <p style={{ color: '#94a3b8' }}><b>Note:</b> The plots in this app are for data preview only. They are intended to help you verify your quantitation and explore your results — not to produce figures for publication. For publication-quality figures, export your data as CSV and re-plot in GraphPad Prism, Python, R, or your preferred tool.</p>

            <p style={{ fontWeight: 600, color: '#7dd3fc', marginBottom: 4 }}>Saving and loading analyses</p>
            <p style={{ marginTop: 0 }}>Use the <b>💾 Save</b> button in the header to save your entire analysis — image, ROI, strips, lanes, band positions, and all settings — to a single <b>.wba</b> file. You will be prompted to choose a filename before the file downloads. To resume later, click <b>📂 Load</b> and select the .wba file; everything will be restored exactly as you left it, including manually adjusted band boxes.</p>
            <p style={{ color: '#94a3b8', marginTop: 0, fontSize: 12 }}><b>Note:</b> For 16-bit TIFF images, the save file stores the display-scaled (8-bit) version of the image. Quantitation results on reload will be computed from 8-bit pixel values rather than the original 16-bit data, which is an acceptable trade-off in most cases. If you need full 16-bit precision, keep the original TIFF and reload it from disk.</p>

            <p style={{ fontWeight: 600, color: '#7dd3fc', marginBottom: 4 }}>Tips</p>
            <ul style={{ marginTop: 0, paddingLeft: 20 }}>
              <li>The app auto-detects image polarity on upload. If quantitation looks wrong, check the <b>Invert Signal</b> setting in Image Adjustments &amp; Analysis — it should be on for dark bands on a light background (film scans), and off for bright bands on a dark background (chemiluminescence).</li>
              <li>Concentration/time units set on the first lane propagate to all lanes automatically.</li>
              <li>When you have two independent experiments side by side, designate a control lane for each series and use <b>Separate ctrl groups</b> in the plot options.</li>
            </ul>

            <div style={{ textAlign: 'right', marginTop: 20 }}>
              <button onClick={() => setShowInstructions(false)} style={{ padding: '6px 20px', background: '#0ea5e9', color: '#fff', border: 'none', borderRadius: 6, cursor: 'pointer', fontSize: 13, fontWeight: 600 }}>Close</button>
            </div>
          </div>
        </div>
      )}

      <div style={{ padding: '12px 20px', borderBottom: '1px solid #1e293b', display: 'flex', alignItems: 'center', gap: 16 }}>
        <span style={{ fontSize: 17, fontWeight: 700, color: '#38bdf8', flexShrink: 0 }}>DMS Western Blot Analyzer</span>
        <div style={{ display: 'flex', gap: 6 }}>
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
              {n === 1 ? '1 · Load Image & ROI' : n === 2 ? '2 · Designate Antibodies' : '3 · Label Lanes & Quantitate'}
            </button>
          ))}
          <button
            onClick={() => { setSaveFileName(`${imgFileName}_analysis`); setSaveModalOpen(true) }}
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

      <div style={{ display: 'flex', flex: 1, overflow: 'hidden', minHeight: 0 }}>

        {/* Sidebar */}
        <div style={{ width: 265, flexShrink: 0, borderRight: '1px solid #1e293b', padding: 14, overflowY: 'auto', display: 'flex', flexDirection: 'column', gap: 12 }}>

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
            <SideSection title="Upload Image">
              <label style={{ display: 'block', cursor: 'pointer', padding: 10, border: '2px dashed #475569', borderRadius: 8, textAlign: 'center', color: '#94a3b8', fontSize: 13 }}>
                Click or drag · PNG / JPG / TIFF
                <div style={{ fontSize: 10, color: '#64748b', marginTop: 3 }}>Select multiple files at once to load as a stack</div>
                <input type="file" multiple accept=".tif,.tiff,.png,.jpg,.jpeg,image/*" style={{ display: 'none' }} onChange={handleUpload} />
              </label>
              {uploadError && <div style={{ fontSize: 11, color: '#f87171', marginTop: 5, wordBreak: 'break-word' }}>{uploadError}</div>}
              {imgSrc && <div style={{ fontSize: 11, color: '#22d3ee', marginTop: 5 }}>{imgW}×{imgH} px</div>}
              {/* Add more images to an existing stack */}
              {imgSrc && (
                <div style={{ marginTop: 8 }}>
                  <label style={{ display: 'block', cursor: 'pointer' }}>
                    <div style={{ ...btnSmall, width: '100%', textAlign: 'center', fontSize: 11 }}>+ Add image(s) to stack</div>
                    <input type="file" multiple accept=".tif,.tiff,.png,.jpg,.jpeg,image/*" style={{ display: 'none' }} onChange={handleAddToStack} />
                  </label>
                  <div style={{ fontSize: 10, color: '#475569', marginTop: 3, lineHeight: 1.4 }}>
                    Adds to the current image without resetting ROI or strips.
                  </div>
                </div>
              )}
            </SideSection>
          )}

          {imgSrc && (
            <SideSection title={<>Image Adjustments &amp; Analysis <span style={{ fontSize: 10, fontWeight: 400, color: '#64748b', textTransform: 'none', letterSpacing: 0 }}>(optional)</span></>} collapsible defaultCollapsed>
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
                  Quantitation only — does not affect display. Toggle this if you think the detection above is wrong.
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
                {stackImages.length <= 1 && (<>
                  <Slider label="Brightness" value={brightness} min={20} max={300} onChange={setBrightness} />
                  <Slider label="Contrast" value={contrast} min={20} max={300} onChange={setContrast} />
                  <div style={{ display: 'flex', gap: 4, marginTop: 6 }}>
                    <button
                      onClick={() => setViewOriginal(v => !v)}
                      style={{ ...btnSmall, flex: 1, background: viewOriginal ? '#0ea5e9' : undefined, color: viewOriginal ? '#fff' : undefined }}>
                      {viewOriginal ? 'A/B: off' : 'A/B compare'}
                    </button>
                    <button onClick={() => { setBrightness(100); setContrast(100); setViewOriginal(false) }}
                      style={{ ...btnSmall, flex: 1 }}>Reset</button>
                  </div>
                  <div style={{ fontSize: 10, color: '#475569', marginTop: 4 }}>
                    A/B compares your brightness/contrast edits — invert stays on.
                    Reset returns to original brightness &amp; contrast.
                  </div>
                </>)}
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
          )}

          {imgSrc && step === 1 && (
            <SideSection title="Draw ROI">
              <p style={{ fontSize: 10, color: '#94a3b8', lineHeight: 1.5, marginBottom: 6 }}>
                Draw a rectangle that encloses all the bands you want to analyze — top to bottom across all antibody strips, and left to right across all lanes. You will divide this region into individual strips (one per antibody) in the next step. Once placed, drag the handles at the midpoint of each edge to resize the ROI, or use the arrow keys to nudge it. If your original image is large, you can crop it to the ROI to make the canvas easier to work with.
              </p>
              {roi ? (<>
                <div style={{ fontSize: 11, color: '#22d3ee', marginBottom: 8 }}>ROI: {Math.round(roi.w)} × {Math.round(roi.h)} px</div>
                <button onClick={() => setRoi(null)} style={{ ...btnSmall, marginBottom: 6, width: '100%' }}>Redraw ROI</button>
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
                <button onClick={() => setStep(2)} style={{ ...btnPrimary, width: '100%' }}>Next: Antibodies →</button>
              </>) : <div style={{ fontSize: 11, color: '#64748b', fontStyle: 'italic' }}>No ROI drawn yet</div>}
            </SideSection>
          )}

          {step === 2 && (
            <SideSection title="Antibody Strips">
              <p style={{ fontSize: 12, color: '#94a3b8', lineHeight: 1.5, marginBottom: 8 }}>List antibodies top-to-bottom, one per line.</p>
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
                <button onClick={() => setStep(3)} style={{ ...btnPrimary, width: '100%', marginTop: 12 }}>Next: Lanes →</button>
              </>)}
            </SideSection>
          )}

          {step === 3 && (<>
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
              <div style={{ marginBottom: 8, display: 'flex', gap: 6 }}>
                <button
                  onClick={() => setReorderMode(m => !m)}
                  style={{ ...btnSmall, flex: 1, background: reorderMode ? '#1e3a5f' : undefined, color: reorderMode ? '#7dd3fc' : undefined, border: reorderMode ? '1px solid #0ea5e9' : 'none' }}>
                  {reorderMode ? 'Done reordering' : 'Reorder lanes'}
                </button>
                <button
                  onClick={() => setLanes(prev => prev.map((l, i) => ({ ...l, order: i + 1 })))}
                  style={{ ...btnSmall }}>
                  Reset order
                </button>
              </div>
              {reorderMode && <div style={{ fontSize: 10, color: '#64748b', marginBottom: 8, lineHeight: 1.4 }}>Edit the numbers to set display order. Lanes are listed in their current order below. Entering a duplicate clears the other lane's number.</div>}
              {(() => {
                const ctrlLanes = lanes.filter(l => l.isNormRef)
                const sortedLanes = [...lanes].sort((a, b) => {
                  if (a.order === null && b.order === null) return 0
                  if (a.order === null) return 1
                  if (b.order === null) return -1
                  return a.order - b.order
                })
                return sortedLanes.map((lane, li) => {
                const ctrlNum = lane.isNormRef ? ctrlLanes.findIndex(l => l.id === lane.id) + 1 : 0
                return (
                  <div key={lane.id} style={{ marginBottom: 8, opacity: lane.active ? 1 : 0.4 }}>
                    <div style={{ display: 'flex', alignItems: 'center', gap: 4, marginBottom: 3, minWidth: 0 }}>
                      {reorderMode
                        ? <input
                            type="number" min={1}
                            value={lane.order ?? ''}
                            onChange={e => {
                              const v = e.target.value === '' ? null : Math.max(1, parseInt(e.target.value, 10))
                              if (v === null || !isNaN(v)) setLaneOrder(lane.id, v)
                            }}
                            style={{ ...inputStyle, width: 32, fontSize: 11, padding: '2px 4px', flexShrink: 0, textAlign: 'center', color: lane.order === null ? '#f87171' : '#7dd3fc' }} />
                        : <span style={{ fontSize: 11, color: '#64748b', width: 16, textAlign: 'right', flexShrink: 0 }}>{lane.order ?? '—'}</span>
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
                      <button onClick={() => removeLane(lane.id)} style={{ ...btnSmall, background: '#7f1d1d', color: '#fca5a5', flexShrink: 0, padding: '3px 6px' }}>×</button>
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
                      {ctrlLanes.length > 1 && !lane.isNormRef && (
                        <button
                          onClick={() => updateLane(lane.id, { normGroup: (lane.normGroup % ctrlLanes.length) + 1 })}
                          title="Click to change which control this lane normalizes to"
                          style={{ fontSize: 9, padding: '2px 5px', background: '#0f172a', color: '#7dd3fc', border: '1px solid #334155', borderRadius: 3, cursor: 'pointer', flexShrink: 0, whiteSpace: 'nowrap' }}>
                          ▸ CTRL{lane.normGroup}
                        </button>
                      )}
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

            <SideSection title="Background Subtraction" collapsible>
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
                  <label style={{ display: 'block', cursor: 'pointer' }}>
                    <div style={{ ...btnSmall, width: '100%', textAlign: 'center', fontSize: 11 }}>+ Add image(s) to stack</div>
                    <input type="file" multiple accept=".tif,.tiff,.png,.jpg,.jpeg,image/*" style={{ display: 'none' }} onChange={handleAddToStack} />
                  </label>
                  {uploadError && <div style={{ fontSize: 10, color: '#f87171', marginTop: 4, wordBreak: 'break-word' }}>{uploadError}</div>}
                </div>
              </SideSection>
            )}
          </>)}
        </div>

        {/* Canvas + Spreadsheet */}
        <div ref={containerRef} style={{ flex: 1, overflowY: 'auto', padding: 16, minWidth: 0 }}>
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
            <canvas ref={canvasRef} width={canvasDisplayW} height={canvasDisplayH}
              style={{ display: 'block', maxWidth: '100%', border: '1px solid #334155', borderRadius: 6, cursor: canvasCursor }}
              onMouseDown={onMouseDown} />
          ) : (
            <div style={{ height: 400, border: '1px dashed #334155', borderRadius: 8, display: 'flex', alignItems: 'center', justifyContent: 'center', color: '#475569', fontSize: 14 }}>
              Upload an image to begin
            </div>
          )}
          {allApproved && strips.length > 0 && activeLanes.length > 0 && (<>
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
                      defaultFilename={`${baseFileName}_curated_stack`}
                      buildRows={() => {
                        const laneHeaders = activeLanes.map((l, i) => {
                          const lbl = l.label ? `Lane ${i + 1} / ${l.label}` : `Lane ${i + 1}`
                          return l.concentration !== null ? `${lbl} (${l.concentration} ${l.unit})` : lbl
                        })
                        const rows: string[][] = [['Source Image', 'Antibody', 'Metric', 'Background', ...laneHeaders]]
                        const fmt = (n: number) => Number.isFinite(n) ? n.toFixed(3) : ''
                        for (const { strip, si, qr } of curatedItems) {
                          rows.push([si.fileName, strip.name, 'Raw Total', fmt(qr.bgTotal), ...qr.rawTotals.map(fmt)])
                          rows.push([si.fileName, strip.name, 'BG Subtracted', fmt(qr.bgTotal), ...qr.bgSubValues.map(fmt)])
                          rows.push([si.fileName, strip.name, 'Normalized', '', ...qr.signals.map(fmt)])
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
          </>)}
        </div>

        {/* Plots */}
        <div style={{ width: plotsExpanded ? 500 : 310, flexShrink: 0, borderLeft: '1px solid #1e293b', display: 'flex', flexDirection: 'column', transition: 'width 0.2s' }}>
          <div style={{ padding: '8px 12px', borderBottom: '1px solid #1e293b', display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
            <span style={{ display: 'flex', alignItems: 'baseline', gap: 6 }}>
              <span style={{ fontSize: 12, fontWeight: 600, color: '#7dd3fc' }}>Plot Preview</span>
              <span style={{ fontSize: 9, color: '#94a3b8' }}>— not publication quality</span>
            </span>
            <button onClick={() => setPlotsExpanded(p => !p)} style={{ ...btnSmall, fontSize: 11 }}>
              {plotsExpanded ? '→ collapse' : '← expand'}
            </button>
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
              <label style={{ display: 'flex', alignItems: 'center', gap: 7, fontSize: 12, cursor: 'pointer' }}>
                <input type="checkbox" checked={!overlapGroups} onChange={e => setOverlapGroups(!e.target.checked)} />
                Separate ctrl groups?
              </label>
            )}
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
                      />
                    ) : (
                      <BarPlot
                        strip={strip} activeLanes={activeLanes}
                        signals={sigs}
                        width={plotW}
                        axisSettings={ax}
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
    </div>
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

function BarPlot({ strip, activeLanes, signals, width, axisSettings }: {
  strip: Strip; activeLanes: Lane[]; signals: number[]; width: number
  axisSettings: PlotAxisSettings
}) {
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
    Plotly.react(divRef.current, [{
      x: xIndices,
      y: signals,
      type: 'bar',
      marker: { color: barColors, line: { color: strip.color, width: 1 } },
      name: strip.name,
    } as Plotly.Data], {
      width, height: 220,
      paper_bgcolor: '#1e293b', plot_bgcolor: '#1e293b', font: { color: '#e2e8f0', size: 10 },
      margin: { t: 28, r: 8, b: 80, l: 52 },
      title: { text: strip.name, font: { size: 12, color: strip.color } },
      xaxis: {
        tickmode: 'array', tickvals: xIndices, ticktext: tickText,
        gridcolor: '#334155', color: '#94a3b8', tickangle: -45, automargin: true,
      },
      yaxis: {
        title: isNormalized ? 'Signal / Control' : 'Signal (AU)',
        range: [yMin, yMax], gridcolor: '#334155', color: '#94a3b8',
        nticks: yNdiv ?? undefined,
      },
      showlegend: false,
    }, { responsive: false, modeBarButtonsToRemove: ['toImage'] as any })
  }, [strip, activeLanes, signals, width, axisSettings])

  return (<>
    <div ref={divRef} style={{ width, height: 220 }} />
    <ExportPNG divRef={divRef} defaultTitle={strip.name} />
  </>)
}

// ─── Single ctrl group plot (used when groups are shown separately) ───────────

function SingleGroupPlot({ strip, groupLanes, groupSignals, groupLabel, seriesColor, width, showDoseResponse, fitType, axisSettings, connectLines }: {
  strip: Strip; groupLanes: Lane[]; groupSignals: number[]; groupLabel: string; seriesColor?: string; width: number
  showDoseResponse: boolean; fitType: FitType; axisSettings: PlotAxisSettings; connectLines?: boolean
}) {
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
    const xTitle = hasConc ? (unit || 'value') : 'Lane'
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
      title: { text: `${strip.name} — ${groupLabel}`, font: { size: 11, color } },
      xaxis: { title: xTitle, type: useLog ? 'log' : 'linear', gridcolor: '#334155', color: '#94a3b8', range: xRange, nticks: xNdiv ?? undefined },
      yaxis: { title: 'Signal / Control', range: [yMin, effectiveYMax], gridcolor: '#334155', color: '#94a3b8', nticks: yNdiv ?? undefined },
      showlegend: false, shapes: shapes as Plotly.Shape[], annotations: annotations as Plotly.Annotations[],
    }, { responsive: false, modeBarButtonsToRemove: ['toImage'] as any })
  }, [strip, groupLanes, groupSignals, groupLabel, seriesColor, width, showDoseResponse, fitType, axisSettings, connectLines])

  return (<>
    <div ref={divRef} style={{ width, height: 200 }} />
    <ExportPNG divRef={divRef} defaultTitle={`${strip.name}_${groupLabel}`} />
  </>)
}

// ─── Plot per strip ───────────────────────────────────────────────────────────

function PlotStrip({ strip, activeLanes, signals, width, axisSettings, showDoseResponse, fitType, overlapGroups, seriesList, connectLines }: {
  strip: Strip; activeLanes: Lane[]; signals: number[]; width: number
  axisSettings: PlotAxisSettings; showDoseResponse: boolean; fitType: FitType; overlapGroups: boolean
  seriesList: Series[]; connectLines: boolean
}) {
  const divRef = useRef<HTMLDivElement>(null)

  // Compute groups at render time so the conditional below can use them
  type Group = { laneIdxs: number[]; ctrlIdx: number | null; label: string }
  const groups: Group[] = []
  {
    let cur: Group = { laneIdxs: [], ctrlIdx: null, label: '' }
    groups.push(cur)
    activeLanes.forEach((lane, i) => {
      if (lane.isNormRef && cur.laneIdxs.length > 0) {
        cur = { laneIdxs: [], ctrlIdx: null, label: '' }
        groups.push(cur)
      }
      cur.laneIdxs.push(i)
      if (lane.isNormRef) cur.ctrlIdx = cur.laneIdxs.length - 1
    })
    // Label each group by its ctrl lane so plot titles are unambiguous
    groups.forEach((g, gi) => {
      const ctrlLane = g.ctrlIdx !== null ? activeLanes[g.laneIdxs[g.ctrlIdx]] : null
      const ctrlName = ctrlLane?.label || `Group ${gi + 1}`
      g.label = `CTRL${gi + 1}: ${ctrlName}`
    })
  }

  useEffect(() => {
    if (!divRef.current || !overlapGroups) return

    // Re-derive groups inside the effect (pure computation — cheap)
    type G = { laneIdxs: number[]; ctrlIdx: number | null; label: string }
    const effGroups: G[] = []
    let cur: G = { laneIdxs: [], ctrlIdx: null, label: strip.name }
    effGroups.push(cur)
    activeLanes.forEach((lane, i) => {
      if (lane.isNormRef && cur.laneIdxs.length > 0) {
        cur = { laneIdxs: [], ctrlIdx: null, label: lane.label || `Group ${effGroups.length + 1}` }
        effGroups.push(cur)
      }
      cur.laneIdxs.push(i)
      if (lane.isNormRef) cur.ctrlIdx = cur.laneIdxs.length - 1
    })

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
          // Only include positive concentrations in fit
          if (rawConc > 0) { fitXs.push(rawConc); fitYs.push(y) }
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
    const xTitle = hasConc ? (unit || 'value') : 'Lane'
    const yTitle = isNormalized ? 'Signal / Control' : 'Signal (AU)'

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
      title: { text: strip.name, font: { size: 12, color: strip.color } },
      xaxis: {
        title: { text: xTitle, standoff: 4 }, type: xaxisType, gridcolor: '#334155', color: '#94a3b8',
        range: xRange,
        nticks: xNdiv ?? undefined,
      },
      yaxis: {
        title: yTitle, range: [yMin, effectiveYMax], gridcolor: '#334155', color: '#94a3b8',
        nticks: yNdiv ?? undefined,
      },
      showlegend: multiSeries,
      legend: { orientation: 'h', x: 0.5, xanchor: 'center', y: -0.28, yanchor: 'top', font: { size: 9 }, itemwidth: 18 },
      shapes: shapes as Plotly.Shape[],
      annotations: annotations as Plotly.Annotations[],
    }, { responsive: false, modeBarButtonsToRemove: ['toImage'] as any })
  }, [strip, activeLanes, signals, width, axisSettings, showDoseResponse, fitType, overlapGroups, seriesList, connectLines])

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
          />
        ))}
      </div>
    )
  }

  return (<>
    <div ref={divRef} style={{ width, height: 220 }} />
    <ExportPNG divRef={divRef} defaultTitle={strip.name} />
  </>)
}

// ─── Combined bar plot (overlap, grouped by lane) ────────────────────────────

function CombinedBarPlot({ strips, activeLanes, quantResults, width }: {
  strips: Strip[]
  activeLanes: Lane[]
  quantResults: Map<string, QuantResult>
  width: number
}) {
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
      title: { text: 'Combined', font: { size: 12, color: '#e2e8f0' } },
      barmode: 'group',
      xaxis: {
        tickmode: 'array', tickvals: xIndices, ticktext: tickText,
        gridcolor: '#334155', color: '#94a3b8', tickangle: -45, automargin: true,
      },
      yaxis: {
        title: isNormalized ? 'Signal / Control' : 'Signal (AU)',
        range: [0, effectiveYMax], gridcolor: '#334155', color: '#94a3b8',
      },
      showlegend: true,
      legend: { font: { size: 9 } },
    }, { responsive: false, modeBarButtonsToRemove: ['toImage'] as any })
  }, [strips, activeLanes, quantResults, width])

  const comboTitle = `combo_${strips.map(s => s.name).join('_')}`
  return (<>
    <div ref={divRef} style={{ width, height: 280, borderBottom: '1px solid #334155' }} />
    <ExportPNG divRef={divRef} defaultTitle={comboTitle} />
  </>)
}

// ─── Combined (overlap) plot ──────────────────────────────────────────────────

function CombinedPlot({ strips, activeLanes, quantResults, showDoseResponse, fitType, width, connectLines }: {
  strips: Strip[]
  activeLanes: Lane[]
  quantResults: Map<string, QuantResult>
  showDoseResponse: boolean
  fitType: FitType
  width: number
  connectLines: boolean
}) {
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

    strips.forEach((strip, si) => {
      const qr = quantResults.get(strip.id); if (!qr) return
      const ys = qr.signals

      const plotXs = activeLanes.map((l, i) => {
        if (!hasConc) return i + 1
        const c = l.concentration ?? 0
        return (useLog && c === 0) ? pseudoZeroX : c
      })
      const fitXs: number[] = []
      const fitYs: number[] = []
      activeLanes.forEach((l, i) => {
        const c = l.concentration ?? 0
        if (c > 0) { fitXs.push(c); fitYs.push(ys[i] ?? 0) }
      })

      const traceMode = strip.isNegCtrl ? 'lines+markers' : (connectLines ? 'lines+markers' : 'markers')
      const traceLine = strip.isNegCtrl ? { color: strip.color, width: 1.5, dash: 'dot' as const } : (connectLines ? { color: strip.color, width: 1.5 } : undefined)
      traces.push({ x: plotXs, y: ys, mode: traceMode, type: 'scatter', name: strip.name, marker: { color: strip.color, size: 8 }, line: traceLine } as Plotly.Data)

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
              x: ec50X, y: 0.97 - si * 0.1, yref: 'paper', xanchor: 'left',
              text: unit ? `${strip.name} EC50 = ${fmtEC50(result.ec50Val)} ${unit}` : `${strip.name} EC50 = ${fmtEC50(result.ec50Val)}`,
              showarrow: false, font: { size: 8, color: strip.color },
              bgcolor: 'rgba(15,23,42,0.85)', bordercolor: strip.color, borderwidth: 1, borderpad: 2,
            } as Partial<Plotly.Annotations>)
          }
        }
      }
    })

    // Auto y range from all plotted y values
    const allPlotYs = strips.flatMap(strip => {
      const qr = quantResults.get(strip.id); if (!qr) return []
      return activeLanes.map((l, i) => qr.signals[i] ?? 0)
    }).filter(y => isFinite(y))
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

    Plotly.react(divRef.current, traces, {
      width, height: 250,
      paper_bgcolor: '#1e293b', plot_bgcolor: '#1e293b', font: { color: '#e2e8f0', size: 10 },
      margin: { t: 28, r: 8, b: 44, l: 52 },
      title: { text: 'Combined', font: { size: 12, color: '#e2e8f0' } },
      xaxis: { title: hasConc ? (unit || 'value') : 'Lane', type: useLog ? 'log' : 'linear', gridcolor: '#334155', color: '#94a3b8', range: xRangeCombined },
      yaxis: { title: 'Signal', range: [0, effectiveYMax], gridcolor: '#334155', color: '#94a3b8' },
      showlegend: true, legend: { font: { size: 9 } },
      shapes: shapes as Plotly.Shape[],
      annotations: annotations as Plotly.Annotations[],
    }, { responsive: false, modeBarButtonsToRemove: ['toImage'] as any })
  }, [strips, activeLanes, quantResults, showDoseResponse, fitType, width, connectLines])

  const comboTitle = `combo_${strips.map(s => s.name).join('_')}`
  return (<>
    <div ref={divRef} style={{ width, height: 250, borderBottom: '1px solid #334155' }} />
    <ExportPNG divRef={divRef} defaultTitle={comboTitle} />
  </>)
}

// ─── Export PNG button (reused by all plot components) ────────────────────────

function ExportPNG({ divRef, defaultTitle }: { divRef: React.RefObject<HTMLDivElement | null>; defaultTitle: string }) {
  const [title, setTitle] = useState<string | null>(null)
  if (title !== null) {
    const doDownload = () => {
      if (!divRef.current) return
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      ;(Plotly as any).downloadImage(divRef.current, { format: 'png', filename: title || defaultTitle })
      setTitle(null)
    }
    return (
      <div style={{ display: 'flex', gap: 4, alignItems: 'center', padding: '3px 4px' }}>
        <input value={title} onChange={e => setTitle(e.target.value)} autoFocus
          onKeyDown={e => { if (e.key === 'Enter') doDownload(); if (e.key === 'Escape') setTitle(null) }}
          style={{ flex: 1, fontSize: 11, padding: '2px 6px', background: '#0f172a', color: '#e2e8f0', border: '1px solid #475569', borderRadius: 4 }} />
        <button onClick={doDownload}
          style={{ fontSize: 10, padding: '2px 8px', background: '#0ea5e9', color: '#fff', border: 'none', borderRadius: 3, cursor: 'pointer' }}>
          Download
        </button>
        <button onClick={() => setTitle(null)}
          style={{ fontSize: 10, padding: '2px 6px', background: '#334155', color: '#94a3b8', border: 'none', borderRadius: 3, cursor: 'pointer' }}>
          ✕
        </button>
      </div>
    )
  }
  return (
    <div style={{ textAlign: 'right', padding: '1px 4px' }}>
      <button onClick={() => setTitle(defaultTitle)}
        style={{ fontSize: 10, padding: '2px 8px', background: '#1e293b', color: '#64748b', border: '1px solid #334155', borderRadius: 3, cursor: 'pointer' }}>
        Export PNG
      </button>
    </div>
  )
}

// ─── Export CSV button (reused by both tables) ───────────────────────────────

function ExportCSV({ defaultFilename, buildRows }: { defaultFilename: string; buildRows: () => string[][] }) {
  const [filename, setFilename] = useState<string | null>(null)
  if (filename !== null) {
    const doDownload = () => {
      downloadCSV((filename.trim() || defaultFilename) + '.csv', buildRows())
      setFilename(null)
    }
    return (
      <div style={{ display: 'flex', gap: 4, alignItems: 'center' }}>
        <input value={filename} onChange={e => setFilename(e.target.value)} autoFocus
          onKeyDown={e => { if (e.key === 'Enter') doDownload(); if (e.key === 'Escape') setFilename(null) }}
          style={{ fontSize: 11, padding: '2px 6px', background: '#0f172a', color: '#e2e8f0', border: '1px solid #475569', borderRadius: 4, width: 200 }} />
        <span style={{ fontSize: 10, color: '#64748b', flexShrink: 0 }}>.csv</span>
        <button onClick={doDownload}
          style={{ fontSize: 10, padding: '2px 8px', background: '#0ea5e9', color: '#fff', border: 'none', borderRadius: 3, cursor: 'pointer', flexShrink: 0 }}>
          Download
        </button>
        <button onClick={() => setFilename(null)}
          style={{ fontSize: 10, padding: '2px 6px', background: '#334155', color: '#94a3b8', border: 'none', borderRadius: 3, cursor: 'pointer' }}>
          ✕
        </button>
      </div>
    )
  }
  return (
    <button onClick={() => setFilename(defaultFilename)} style={{ ...btnSmall, fontSize: 10, padding: '2px 8px' }}>
      Export CSV
    </button>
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
  const lcStrip = strips.find(s => s.isLoadingCtrl)
  const cell: React.CSSProperties = {
    padding: '6px 8px', borderRight: '1px solid #1e293b', textAlign: 'right',
    fontSize: 11, color: '#e2e8f0', whiteSpace: 'nowrap'
  }
  const head: React.CSSProperties = {
    ...cell, background: '#0f172a', color: '#94a3b8', fontSize: 10, fontWeight: 700,
    textAlign: 'center', position: 'sticky', top: 0, zIndex: 1
  }
  const buildRows = () => {
    const laneHeaders = activeLanes.map((l, i) => {
      const lbl = l.label ? `Lane ${i + 1} / ${l.label}` : `Lane ${i + 1}`
      return l.concentration !== null ? `${lbl} (${l.concentration} ${l.unit})` : lbl
    })
    const rows: string[][] = [['Antibody', 'Metric', 'Background', ...laneHeaders]]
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
  return (
    <div style={{ marginTop: 16, overflowX: 'auto', border: '1px solid #334155', borderRadius: 8, paddingBottom: 14 }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', padding: '6px 12px', borderBottom: '1px solid #334155' }}>
        <span style={{ fontSize: 10, fontWeight: 700, color: '#7dd3fc', textTransform: 'uppercase', letterSpacing: '0.07em' }}>Detailed Quantitation</span>
        <ExportCSV defaultFilename={`${imgFileName}_quantitated_bands`} buildRows={buildRows} />
      </div>
      <table style={{ borderCollapse: 'collapse', fontSize: 11, minWidth: '100%' }}>
        <thead>
          <tr>
            <th style={{ ...head, textAlign: 'left', minWidth: 90 }}>Antibody</th>
            <th style={{ ...head, minWidth: 80 }}>Metric</th>
            <th style={{ ...head, minWidth: 70 }}>Background</th>
            {activeLanes.map((lane, i) => (
              <th key={i} style={{ ...head, minWidth: 70 }}>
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
            return (
              <React.Fragment key={strip.id}>
                {/* Row 1: raw total intensity */}
                <tr style={{ background: rowBg }}>
                  <td rowSpan={3} style={{ ...cell, textAlign: 'left', color: strip.color, fontWeight: 700, borderRight: `2px solid ${strip.color}`, verticalAlign: 'middle' }}>{strip.name}</td>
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
  )
}

// ─── Simple normalized signals table ─────────────────────────────────────────

function SimpleTable({ strips, activeLanes, quantResults, imgFileName }: {
  strips: Strip[]; activeLanes: Lane[]; quantResults: Map<string, QuantResult>; imgFileName: string
}) {
  const lcStrip = strips.find(s => s.isLoadingCtrl)
  const cell: React.CSSProperties = {
    padding: '7px 10px', borderRight: '1px solid #1e293b', textAlign: 'right',
    fontSize: 11, color: '#86efac', whiteSpace: 'nowrap'
  }
  const head: React.CSSProperties = {
    ...cell, background: '#0f172a', color: '#94a3b8', fontSize: 10, fontWeight: 700,
    textAlign: 'center', position: 'sticky', top: 0, zIndex: 1
  }
  const buildRows = () => {
    const laneHeaders = activeLanes.map((l, i) => {
      const lbl = l.label ? `Lane ${i + 1} / ${l.label}` : `Lane ${i + 1}`
      return l.concentration !== null ? `${lbl} (${l.concentration} ${l.unit})` : lbl
    })
    const rows: string[][] = [['Antibody', ...laneHeaders]]
    strips.forEach(strip => {
      const qr = quantResults.get(strip.id)
      rows.push([strip.name, ...(qr ? qr.signals.map(v => v.toFixed(3)) : activeLanes.map(() => ''))])
    })
    return rows
  }
  return (
    <div style={{ marginTop: 20, overflowX: 'auto', border: '1px solid #334155', borderRadius: 8, paddingBottom: 14 }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', padding: '6px 12px', borderBottom: '1px solid #334155' }}>
        <span style={{ fontSize: 10, fontWeight: 700, color: '#7dd3fc', textTransform: 'uppercase', letterSpacing: '0.07em' }}>
          Normalized Signals
          {lcStrip
            ? <span style={{ fontSize: 9, color: '#34d399', textTransform: 'none', fontWeight: 400, marginLeft: 6 }}>÷ {lcStrip.name} (loading ctrl)</span>
            : !activeLanes.some(l => l.isNormRef) && <span style={{ fontSize: 9, color: '#f59e0b', textTransform: 'none', fontWeight: 400, marginLeft: 6 }}>(no ctrl lane — showing raw intensities)</span>}
        </span>
        <ExportCSV defaultFilename={`${imgFileName}_quantitated_bands_normalized`} buildRows={buildRows} />
      </div>
      <table style={{ borderCollapse: 'collapse', fontSize: 11, minWidth: '100%' }}>
        <thead>
          <tr>
            <th style={{ ...head, textAlign: 'left', minWidth: 90 }}>Antibody</th>
            {activeLanes.map((lane, i) => (
              <th key={i} style={{ ...head, minWidth: 70 }}>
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
            return (
              <tr key={strip.id} style={{ background: si % 2 === 0 ? '#1e293b' : '#172033' }}>
                <td style={{ ...cell, textAlign: 'left', color: strip.color, fontWeight: 700, borderRight: `2px solid ${strip.color}` }}>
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
  )
}

function SideSection({ title, children, collapsible, defaultCollapsed }: { title: React.ReactNode; children: React.ReactNode; collapsible?: boolean; defaultCollapsed?: boolean }) {
  const [collapsed, setCollapsed] = useState(defaultCollapsed ?? false)
  return (
    <div style={{ background: '#1e293b', borderRadius: 8, padding: '12px 14px', border: '1px solid #334155' }}>
      <div
        onClick={collapsible ? () => setCollapsed(c => !c) : undefined}
        style={{ fontSize: 10, fontWeight: 700, color: '#7dd3fc', marginBottom: collapsed ? 0 : 8, textTransform: 'uppercase', letterSpacing: '0.07em', display: 'flex', justifyContent: 'space-between', alignItems: 'center', cursor: collapsible ? 'pointer' : 'default', userSelect: 'none' }}>
        {title}
        {collapsible && <span style={{ fontSize: 11, color: '#475569' }}>{collapsed ? '▶' : '▼'}</span>}
      </div>
      {!collapsed && children}
    </div>
  )
}

const inputStyle: React.CSSProperties = { background: '#0f172a', border: '1px solid #475569', borderRadius: 5, color: '#e2e8f0', padding: '4px 7px', fontSize: 12, outline: 'none' }
const btnPrimary: React.CSSProperties = { background: '#0c4a6e', color: '#bae6fd', border: 'none', borderRadius: 5, padding: '6px 12px', fontSize: 12, cursor: 'pointer', fontWeight: 600 }
const btnSmall: React.CSSProperties = { background: '#334155', color: '#e2e8f0', border: 'none', borderRadius: 4, padding: '3px 8px', fontSize: 11, cursor: 'pointer' }
