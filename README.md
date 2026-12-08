# DMS Western Blot Analyzer

A browser-based tool for quantifying band intensities from western blot images and generating normalized signal data for downstream analysis.

## What it does

- Load western blot images (PNG, JPG, or TIFF including 16-bit grayscale)
- Define a Region of Interest (ROI) covering the blot
- Assign antibody strips and sample lanes with labels and concentrations
- Automatically detect band positions; manually adjust and approve boxes
- Quantify band intensities with optional local background subtraction
- Normalize signals to a control lane
- Preview results as scatter plots (dose-response with EC50 fitting) or bar charts
- Export quantitation data as CSV for publication-quality plotting in GraphPad, Python, or R

All processing happens entirely in the browser — no data is uploaded to any server.

## How to use

Open the app in your browser and click the **Instructions** button in the top toolbar for a full step-by-step guide.

**Quick overview:**
1. **Load Image & ROI** — Upload your blot image and drag to define the region of interest
2. **Designate Antibodies** — Enter antibody names to generate horizontal strips across the ROI
3. **Label Lanes & Quantitate** — Add lanes, assign labels and concentrations, detect bands, adjust boxes, and approve

## Supported formats

- PNG, JPG, PDF
- TIFF (including 16-bit grayscale from film scanners and imaging systems)
- Multi-channel color images (select R, G, B, or composite channel for quantitation)

## Notes

- The built-in plots are for data preview only and are not intended for publication
- Automatic band detection is a starting point — always inspect and adjust boxes before approving
- Background subtraction is optional but recommended for accurate quantitation

## Running locally

Requires [Node.js](https://nodejs.org) (v18 or later).

```bash
npm install
npm run dev
```

Then open `http://localhost:5175` in your browser.

## Author

David M. Sabatini Lab

## Deployment (Cloudflare)

Live at https://westernblot.sabatinisuite.com. It is a static build served by a Cloudflare Worker with static assets (`wrangler.jsonc`, IOCB account). Nothing runs server-side.

```bash
npm ci
npm run build
npx wrangler deploy
```
