import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import { nodePolyfills } from 'vite-plugin-node-polyfills'
import { readFileSync } from 'fs'

const { version } = JSON.parse(readFileSync('./package.json', 'utf-8'))

export default defineConfig({
  plugins: [react(), nodePolyfills()],
  server: { port: 5175 },
  define: {
    __APP_VERSION__: JSON.stringify(version),
  },
})
