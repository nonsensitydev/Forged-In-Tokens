/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      colors: {
        fit: {
          canvas: "#0B0E14",
          surface: "#111622",
          elevated: "#171D2D",
          border: "#1E2638",
          cyan: "#22D3EE",
          emerald: "#10B981",
          amber: "#F59E0B",
          crimson: "#F43F5E",
          text: "#E2E8F0",
          muted: "#94A3B8"
        }
      },
      fontFamily: {
        sans: ["Inter", "Geist", "system-ui", "-apple-system", "sans-serif"],
        mono: ["JetBrains Mono", "ui-monospace", "SFMono-Regular", "Menlo", "monospace"]
      }
    }
  },
  plugins: []
};
