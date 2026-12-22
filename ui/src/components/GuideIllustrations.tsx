import type { ReactNode } from "react";

const BG = "#0B0E14";
const SURF = "#111622";
const ELEV = "#171D2D";
const LINE = "#1E2638";
const CYAN = "#22D3EE";
const EMERALD = "#10B981";
const AMBER = "#F59E0B";
const ROSE = "#F43F5E";
const TEXT = "#E2E8F0";
const MUTED = "#94A3B8";
const DIM = "#475569";

function Frame({ label, children }: { label: string; children: ReactNode }) {
  return (
    <svg
      viewBox="0 0 640 190"
      role="img"
      aria-label={label}
      className="w-full h-auto rounded border border-fit-border bg-[#0B0E14] block"
    >
      <defs>
        <pattern id="fit-guide-grid" width="24" height="24" patternUnits="userSpaceOnUse">
          <path d="M 24 0 L 0 0 0 24" fill="none" stroke="#141A29" strokeWidth="1" />
        </pattern>
        <marker
          id="fit-arrow-cyan"
          viewBox="0 0 10 10"
          refX="8"
          refY="5"
          markerWidth="6"
          markerHeight="6"
          orient="auto-start-reverse"
        >
          <path d="M 0 1 L 10 5 L 0 9 z" fill={CYAN} />
        </marker>
        <marker
          id="fit-arrow-emerald"
          viewBox="0 0 10 10"
          refX="8"
          refY="5"
          markerWidth="6"
          markerHeight="6"
          orient="auto-start-reverse"
        >
          <path d="M 0 1 L 10 5 L 0 9 z" fill={EMERALD} />
        </marker>
        <marker
          id="fit-arrow-amber"
          viewBox="0 0 10 10"
          refX="8"
          refY="5"
          markerWidth="6"
          markerHeight="6"
          orient="auto-start-reverse"
        >
          <path d="M 0 1 L 10 5 L 0 9 z" fill={AMBER} />
        </marker>
      </defs>
      <rect width="640" height="190" fill={BG} />
      <rect width="640" height="190" fill="url(#fit-guide-grid)" opacity="0.65" />
      {children}
    </svg>
  );
}

export function GuideIllustration({ topicId }: { topicId: string }) {
  switch (topicId) {
    case "start":
      return (
        <Frame label="A project folder holding settings, reading data, saved models, and test scores together">
          {/* Root folder */}
          <rect x="44" y="54" width="166" height="82" rx="5" fill={SURF} stroke={CYAN} strokeWidth="1.5" />
          <path d="M44 54 h56 l10 12 h-66 z" fill={CYAN} opacity="0.22" />
          <text x="58" y="84" fill={CYAN} fontSize="12" fontFamily="JetBrains Mono" fontWeight="600">
            my-thai-llm/
          </text>
          <text x="58" y="104" fill={MUTED} fontSize="10.5" fontFamily="sans-serif">
            One tidy home for
          </text>
          <text x="58" y="120" fill={MUTED} fontSize="10.5" fontFamily="sans-serif">
            your whole model
          </text>

          {/* Branch lines */}
          <path d="M210 95 H258 M258 34 V154" stroke={LINE} strokeWidth="1.5" fill="none" />
          <path d="M258 34 H292 M258 74 H292 M258 114 H292 M258 154 H292" stroke={LINE} strokeWidth="1.5" />

          {[
            { y: 18, name: "fit.yaml", desc: "Your model recipe & size", color: CYAN },
            { y: 58, name: "artifacts/", desc: "Tokenizer & cleaned text", color: EMERALD },
            { y: 98, name: "checkpoints/", desc: "Saved snapshots of learning", color: AMBER },
            { y: 138, name: "exports/", desc: "Ready-to-use final model", color: TEXT },
          ].map((item) => (
            <g key={item.name}>
              <rect x="292" y={item.y} width="302" height="32" rx="4" fill={SURF} stroke={LINE} />
              <rect x="292" y={item.y} width="4" height="32" rx="2" fill={item.color} />
              <text x="308" y={item.y + 20} fill={item.color} fontSize="11.5" fontFamily="JetBrains Mono">
                {item.name}
              </text>
              <text x="424" y={item.y + 20} fill={MUTED} fontSize="11" fontFamily="sans-serif">
                {item.desc}
              </text>
            </g>
          ))}
        </Frame>
      );

    case "search":
      return (
        <Frame label="Searching and filtering public datasets by language, type, and license">
          {/* Search bar */}
          <rect x="44" y="24" width="552" height="36" rx="4" fill={SURF} stroke={CYAN} strokeWidth="1.2" />
          <circle cx="68" cy="42" r="7" fill="none" stroke={CYAN} strokeWidth="1.8" />
          <line x1="73" y1="47" x2="79" y2="53" stroke={CYAN} strokeWidth="1.8" />
          <text x="92" y="46" fill={TEXT} fontSize="12" fontFamily="JetBrains Mono">
            Search datasets…
          </text>
          <rect x="330" y="31" width="76" height="22" rx="3" fill={ELEV} stroke={LINE} />
          <text x="368" y="46" fill={CYAN} fontSize="10" textAnchor="middle" fontFamily="JetBrains Mono">
            Thai (th)
          </text>
          <rect x="414" y="31" width="84" height="22" rx="3" fill={ELEV} stroke={LINE} />
          <text x="456" y="46" fill={EMERALD} fontSize="10" textAnchor="middle" fontFamily="JetBrains Mono">
            Chat / SFT
          </text>
          <rect x="506" y="31" width="80" height="22" rx="3" fill={CYAN} />
          <text x="546" y="46" fill={BG} fontSize="10.5" fontWeight="700" textAnchor="middle" fontFamily="JetBrains Mono">
            Find
          </text>

          {/* 3 Result rows */}
          {[
            { y: 78, name: "thai-instruct-clean", tag: "CC-BY-4.0", dl: "120k downloads", ok: true },
            { y: 114, name: "thai-web-corpus-mini", tag: "Apache-2.0", dl: "84k downloads", ok: true },
            { y: 150, name: "mystery-eval-test-set", tag: "Filtered out", dl: "Quiz kept separate", ok: false },
          ].map((row) => (
            <g key={row.name}>
              <rect
                x="44"
                y={row.y}
                width="552"
                height="28"
                rx="3"
                fill={SURF}
                stroke={row.ok ? LINE : ROSE}
                strokeOpacity={row.ok ? 1 : 0.45}
              />
              <circle cx="62" cy={row.y + 14} r="4" fill={row.ok ? EMERALD : ROSE} />
              <text
                x="76"
                y={row.y + 18}
                fill={row.ok ? TEXT : MUTED}
                fontSize="11.5"
                fontFamily="JetBrains Mono"
                textDecoration={row.ok ? undefined : "line-through"}
              >
                {row.name}
              </text>
              <text x="360" y={row.y + 18} fill={row.ok ? CYAN : ROSE} fontSize="10.5" fontFamily="JetBrains Mono">
                {row.tag}
              </text>
              <text x="580" y={row.y + 18} fill={MUTED} fontSize="10.5" textAnchor="end" fontFamily="sans-serif">
                {row.dl}
              </text>
            </g>
          ))}
        </Frame>
      );

    case "import":
      return (
        <Frame label="Comparing pointing directly at source files with zero extra disk usage versus making a copy">
          {/* External Drive */}
          <rect x="38" y="42" width="164" height="106" rx="5" fill={SURF} stroke={CYAN} strokeWidth="1.4" />
          <rect x="54" y="58" width="132" height="18" rx="3" fill={ELEV} />
          <text x="120" y="71" fill={CYAN} fontSize="10.5" textAnchor="middle" fontFamily="JetBrains Mono">
            /datasets/thai
          </text>
          <rect x="54" y="84" width="132" height="16" rx="2" fill={ELEV} stroke={LINE} />
          <text x="64" y="96" fill={TEXT} fontSize="9.5" fontFamily="JetBrains Mono">
            part-000.parquet
          </text>
          <rect x="54" y="105" width="132" height="16" rx="2" fill={ELEV} stroke={LINE} />
          <text x="64" y="117" fill={TEXT} fontSize="9.5" fontFamily="JetBrains Mono">
            part-001.parquet
          </text>
          <text x="120" y="138" fill={MUTED} fontSize="9.5" textAnchor="middle" fontFamily="sans-serif">
            Original folder (stays safe)
          </text>

          {/* Direct pointer (top) */}
          <path
            d="M204 72 C 260 54, 300 54, 358 64"
            fill="none"
            stroke={EMERALD}
            strokeWidth="2"
            strokeDasharray="6 4"
            markerEnd="url(#fit-arrow-emerald)"
          />
          <rect x="364" y="34" width="238" height="58" rx="4" fill={SURF} stroke={EMERALD} strokeWidth="1.2" />
          <text x="380" y="56" fill={EMERALD} fontSize="11.5" fontWeight="600" fontFamily="sans-serif">
            Do not copy files (Default)
          </text>
          <text x="380" y="75" fill={MUTED} fontSize="10.5" fontFamily="sans-serif">
            FIT reads straight from source · 0 extra GB
          </text>

          {/* Copy mode (bottom) */}
          <path
            d="M204 118 C 260 136, 300 136, 358 128"
            fill="none"
            stroke={AMBER}
            strokeWidth="2"
            markerEnd="url(#fit-arrow-amber)"
          />
          <rect x="364" y="104" width="238" height="58" rx="4" fill={SURF} stroke={AMBER} strokeWidth="1.2" />
          <text x="380" y="126" fill={AMBER} fontSize="11.5" fontWeight="600" fontFamily="sans-serif">
            Copies files to project folder
          </text>
          <text x="380" y="145" fill={MUTED} fontSize="10.5" fontFamily="sans-serif">
            Duplicates files · uses extra drive space
          </text>
        </Frame>
      );

    case "clean":
      return (
        <Frame label="A cleaning funnel that removes messy repeats and splits text into Practice and a hidden Quiz">
          {/* Raw pile */}
          <rect x="36" y="42" width="128" height="106" rx="4" fill={SURF} stroke={LINE} />
          <text x="100" y="64" fill={TEXT} fontSize="11.5" fontWeight="600" textAnchor="middle" fontFamily="sans-serif">
            Raw Stories
          </text>
          <rect x="52" y="78" width="96" height="8" rx="2" fill={CYAN} opacity="0.7" />
          <rect x="52" y="92" width="96" height="8" rx="2" fill={ROSE} opacity="0.65" />
          <rect x="52" y="106" width="96" height="8" rx="2" fill={EMERALD} opacity="0.7" />
          <rect x="52" y="120" width="96" height="8" rx="2" fill={AMBER} opacity="0.55" />

          <line x1="164" y1="95" x2="210" y2="95" stroke={CYAN} strokeWidth="2" markerEnd="url(#fit-arrow-cyan)" />

          {/* Funnel */}
          <polygon points="216,38 352,38 318,120 250,120" fill={ELEV} stroke={CYAN} strokeWidth="1.4" />
          <text x="284" y="68" fill={CYAN} fontSize="11" fontWeight="600" textAnchor="middle" fontFamily="sans-serif">
            Wash &amp; Sort
          </text>
          <text x="284" y="86" fill={MUTED} fontSize="9.5" textAnchor="middle" fontFamily="sans-serif">
            Fix broken spelling
          </text>
          <text x="284" y="100" fill={MUTED} fontSize="9.5" textAnchor="middle" fontFamily="sans-serif">
            Drop spam &amp; copies
          </text>
          {/* Trash drop */}
          <line x1="284" y1="120" x2="284" y2="148" stroke={ROSE} strokeWidth="1.6" strokeDasharray="3 3" />
          <rect x="234" y="148" width="100" height="24" rx="3" fill={SURF} stroke={ROSE} strokeOpacity="0.6" />
          <text x="284" y="164" fill={ROSE} fontSize="10" textAnchor="middle" fontFamily="sans-serif">
            Duplicates removed
          </text>

          {/* Split outputs */}
          <path d="M352 72 L416 58" stroke={CYAN} strokeWidth="2" markerEnd="url(#fit-arrow-cyan)" />
          <path d="M352 88 L416 128" stroke={EMERALD} strokeWidth="2" markerEnd="url(#fit-arrow-emerald)" />

          <rect x="424" y="28" width="178" height="58" rx="4" fill={SURF} stroke={CYAN} strokeWidth="1.3" />
          <text x="440" y="51" fill={CYAN} fontSize="12" fontWeight="600" fontFamily="sans-serif">
            Practice Pile (~95%)
          </text>
          <text x="440" y="70" fill={MUTED} fontSize="10.5" fontFamily="sans-serif">
            Model reads this to learn
          </text>

          <rect x="424" y="104" width="178" height="58" rx="4" fill={SURF} stroke={EMERALD} strokeWidth="1.3" />
          <text x="440" y="127" fill={EMERALD} fontSize="12" fontWeight="600" fontFamily="sans-serif">
            Fair Quiz Pile (~5%)
          </text>
          <text x="440" y="146" fill={MUTED} fontSize="10.5" fontFamily="sans-serif">
            Hidden until grading time
          </text>
        </Frame>
      );

    case "tokens":
      return (
        <Frame label="A Thai and English sentence chopped into small colored pieces and turned into number IDs">
          {/* Sentence box */}
          <rect x="112" y="20" width="416" height="36" rx="4" fill={SURF} stroke={LINE} />
          <text x="320" y="43" fill={TEXT} fontSize="15" textAnchor="middle" fontFamily="sans-serif">
            สวัสดีครับ Hello world
          </text>

          <line x1="205" y1="56" x2="145" y2="82" stroke={CYAN} strokeWidth="1.5" />
          <line x1="280" y1="56" x2="265" y2="82" stroke={EMERALD} strokeWidth="1.5" />
          <line x1="360" y1="56" x2="385" y2="82" stroke={AMBER} strokeWidth="1.5" />
          <line x1="435" y1="56" x2="505" y2="82" stroke={CYAN} strokeWidth="1.5" />

          {/* Token chips */}
          {[
            { x: 76, w: 112, tok: "สวัสดี", id: "4821", color: CYAN },
            { x: 204, w: 112, tok: "ครับ", id: "1094", color: EMERALD },
            { x: 332, w: 112, tok: " Hello", id: "9902", color: AMBER },
            { x: 460, w: 112, tok: " world", id: "3417", color: CYAN },
          ].map((c) => (
            <g key={c.id}>
              <rect x={c.x} y="86" width={c.w} height="36" rx="4" fill={ELEV} stroke={c.color} strokeWidth="1.3" />
              <text x={c.x + c.w / 2} y="109" fill={TEXT} fontSize="13" textAnchor="middle" fontFamily="sans-serif">
                {c.tok}
              </text>
              <line x1={c.x + c.w / 2} y1="122" x2={c.x + c.w / 2} y2="140" stroke={DIM} strokeWidth="1.2" />
              <rect x={c.x + 14} y="140" width={c.w - 28} height="28" rx="3" fill={SURF} stroke={LINE} />
              <text
                x={c.x + c.w / 2}
                y="158"
                fill={c.color}
                fontSize="12"
                fontFamily="JetBrains Mono"
                textAnchor="middle"
              >
                #{c.id}
              </text>
            </g>
          ))}
        </Frame>
      );

    case "settings":
      return (
        <Frame label="Comparing small, medium, and large stacked brain layers and their memory bars">
          {[
            { x: 48, label: "50M–125M", note: "Fast test", layers: 3, bar: 40, color: EMERALD },
            { x: 238, label: "470M–1B", note: "Sweet spot", layers: 5, bar: 92, color: CYAN },
            { x: 428, label: "3B–7B", note: "Big GPU", layers: 7, bar: 148, color: AMBER },
          ].map((m) => (
            <g key={m.label}>
              <rect x={m.x} y="24" width="164" height="142" rx="4" fill={SURF} stroke={LINE} />
              <text x={m.x + 82} y="44" fill={m.color} fontSize="12" fontWeight="700" textAnchor="middle" fontFamily="JetBrains Mono">
                {m.label}
              </text>
              <text x={m.x + 82} y="59" fill={MUTED} fontSize="10" textAnchor="middle" fontFamily="sans-serif">
                {m.note}
              </text>
              {Array.from({ length: m.layers }).map((_, i) => (
                <rect
                  key={i}
                  x={m.x + 32}
                  y={124 - i * 8}
                  width="100"
                  height="6"
                  rx="2"
                  fill={m.color}
                  opacity={0.35 + i * 0.09}
                />
              ))}
              <rect x={m.x + 14} y="142" width="136" height="8" rx="2" fill={BG} />
              <rect x={m.x + 14} y="142" width={(m.bar / 160) * 136} height="8" rx="2" fill={m.color} />
              <text x={m.x + 82} y="160" fill={MUTED} fontSize="9" textAnchor="middle" fontFamily="sans-serif">
                Memory &amp; time needed
              </text>
            </g>
          ))}
        </Frame>
      );

    case "time":
      return (
        <Frame label="Stopwatch speed gauge and GPU memory meter estimating total training time">
          {/* Speed dial */}
          <g transform="translate(150,115)">
            <path d="M -70 0 A 70 70 0 0 1 70 0" fill="none" stroke={LINE} strokeWidth="14" strokeLinecap="round" />
            <path d="M -70 0 A 70 70 0 0 1 36 -60" fill="none" stroke={CYAN} strokeWidth="14" strokeLinecap="round" />
            <line x1="0" y1="0" x2="28" y2="-48" stroke={TEXT} strokeWidth="3" strokeLinecap="round" />
            <circle cx="0" cy="0" r="6" fill={CYAN} />
            <text x="0" y="28" fill={TEXT} fontSize="13" fontWeight="600" textAnchor="middle" fontFamily="JetBrains Mono">
              6,200 tok/s
            </text>
            <text x="0" y="45" fill={MUTED} fontSize="10" textAnchor="middle" fontFamily="sans-serif">
              Measured speed
            </text>
          </g>

          {/* Formula card */}
          <rect x="266" y="40" width="180" height="110" rx="4" fill={SURF} stroke={LINE} />
          <text x="356" y="64" fill={CYAN} fontSize="11" fontWeight="600" textAnchor="middle" fontFamily="sans-serif">
            Simple Time Math
          </text>
          <text x="356" y="90" fill={TEXT} fontSize="11" textAnchor="middle" fontFamily="JetBrains Mono">
            Total tokens
          </text>
          <line x1="296" y1="98" x2="416" y2="98" stroke={MUTED} strokeWidth="1.2" />
          <text x="356" y="114" fill={TEXT} fontSize="11" textAnchor="middle" fontFamily="JetBrains Mono">
            Measured tok/s
          </text>
          <text x="356" y="136" fill={EMERALD} fontSize="12" fontWeight="700" textAnchor="middle" fontFamily="JetBrains Mono">
            = ETA on your PC
          </text>

          {/* VRAM bar */}
          <rect x="478" y="34" width="122" height="122" rx="4" fill={SURF} stroke={LINE} />
          <text x="539" y="54" fill={TEXT} fontSize="11" fontWeight="600" textAnchor="middle" fontFamily="sans-serif">
            GPU Memory
          </text>
          <rect x="515" y="66" width="48" height="64" rx="3" fill={BG} stroke={LINE} />
          <rect x="515" y="88" width="48" height="42" rx="2" fill={EMERALD} opacity="0.8" />
          <line x1="506" y1="74" x2="572" y2="74" stroke={AMBER} strokeWidth="1.5" strokeDasharray="3 2" />
          <text x="539" y="146" fill={EMERALD} fontSize="10" textAnchor="middle" fontFamily="JetBrains Mono">
            Safe headroom
          </text>
        </Frame>
      );

    case "training":
      return (
        <Frame label="Training mistake curve dropping steadily downward with pinned saved checkpoints">
          <rect x="48" y="22" width="544" height="146" rx="4" fill={SURF} stroke={LINE} />
          {/* Grid lines */}
          <line x1="88" y1="54" x2="564" y2="54" stroke={LINE} strokeDasharray="3 3" />
          <line x1="88" y1="92" x2="564" y2="92" stroke={LINE} strokeDasharray="3 3" />
          <line x1="88" y1="130" x2="564" y2="130" stroke={LINE} />
          <text x="80" y="58" fill={MUTED} fontSize="9.5" textAnchor="end" fontFamily="sans-serif">
            High
          </text>
          <text x="80" y="133" fill={MUTED} fontSize="9.5" textAnchor="end" fontFamily="sans-serif">
            Low
          </text>
          <text x="326" y="154" fill={MUTED} fontSize="10" textAnchor="middle" fontFamily="sans-serif">
            Practice steps → (lower curve = smarter guesses)
          </text>

          {/* Practice loss */}
          <path
            d="M 96 42 Q 165 88, 240 100 T 390 118 T 552 126"
            fill="none"
            stroke={CYAN}
            strokeWidth="2.5"
          />
          {/* Quiz loss */}
          <path
            d="M 96 50 Q 175 94, 248 106 T 398 122 T 552 130"
            fill="none"
            stroke={EMERALD}
            strokeWidth="2"
            strokeDasharray="5 4"
          />

          {/* Checkpoint pins */}
          {[
            { cx: 240, cy: 100, label: "Save 1" },
            { cx: 390, cy: 118, label: "Save 2" },
            { cx: 540, cy: 126, label: "Best" },
          ].map((pin) => (
            <g key={pin.label}>
              <line x1={pin.cx} y1={pin.cy} x2={pin.cx} y2="130" stroke={AMBER} strokeWidth="1.2" />
              <circle cx={pin.cx} cy={pin.cy} r="5" fill={AMBER} />
              <text x={pin.cx} y={pin.cy - 10} fill={AMBER} fontSize="9.5" textAnchor="middle" fontFamily="JetBrains Mono">
                {pin.label}
              </text>
            </g>
          ))}

          {/* Legend */}
          <rect x="408" y="32" width="154" height="36" rx="3" fill={BG} stroke={LINE} />
          <line x1="418" y1="45" x2="436" y2="45" stroke={CYAN} strokeWidth="2.2" />
          <text x="442" y="48" fill={TEXT} fontSize="9.5" fontFamily="sans-serif">
            Practice mistakes
          </text>
          <line x1="418" y1="59" x2="436" y2="59" stroke={EMERALD} strokeWidth="2" strokeDasharray="4 3" />
          <text x="442" y="62" fill={TEXT} fontSize="9.5" fontFamily="sans-serif">
            Quiz mistakes
          </text>
        </Frame>
      );

    case "chat":
      return (
        <Frame label="Chat training masks out the user question and only grades the assistant reply">
          {/* User bubble (masked) */}
          <rect x="52" y="26" width="320" height="44" rx="6" fill={ELEV} stroke={DIM} strokeDasharray="4 3" />
          <text x="68" y="44" fill={MUTED} fontSize="9.5" fontFamily="JetBrains Mono">
            USER · IGNORED IN SCORE
          </text>
          <text x="68" y="60" fill={TEXT} fontSize="12" fontFamily="sans-serif">
            ทำไมท้องฟ้าถึงเป็นสีฟ้า?
          </text>

          {/* Assistant bubble (graded) */}
          <rect x="194" y="88" width="394" height="60" rx="6" fill={SURF} stroke={EMERALD} strokeWidth="1.6" />
          <rect x="194" y="88" width="5" height="60" rx="2" fill={EMERALD} />
          <text x="212" y="108" fill={EMERALD} fontSize="9.5" fontFamily="JetBrains Mono" fontWeight="600">
            ASSISTANT · PRACTICED &amp; SCORED
          </text>
          <text x="212" y="128" fill={TEXT} fontSize="12" fontFamily="sans-serif">
            เพราะแสงสีฟ้ากระจายในอากาศได้มากกว่าสีอื่นครับ
          </text>
          <rect x="524" y="122" width="52" height="18" rx="3" fill={CYAN} fillOpacity="0.2" stroke={CYAN} />
          <text x="550" y="135" fill={CYAN} fontSize="9.5" textAnchor="middle" fontFamily="JetBrains Mono">
            &lt;eos&gt;
          </text>

          <text x="320" y="172" fill={MUTED} fontSize="10.5" textAnchor="middle" fontFamily="sans-serif">
            The model only learns to write the green answer and stop at &lt;eos&gt;.
          </text>
        </Frame>
      );

    case "tools":
      return (
        <Frame label="How tool calling works: user asks, model requests a helper, your app approves and returns the fact, model explains">
          {[
            { x: 26, w: 132, title: "1. User asks", sub: "Weather in Bangkok?", color: TEXT },
            { x: 180, w: 136, title: "2. Model asks app", sub: 'get_weather("BKK")', color: CYAN },
            { x: 338, w: 134, title: "3. App runs safely", sub: "Checks & returns 33°C", color: AMBER },
            { x: 494, w: 120, title: "4. Final reply", sub: "It is 33°C today!", color: EMERALD },
          ].map((step, i) => (
            <g key={step.title}>
              <rect x={step.x} y="44" width={step.w} height="86" rx="4" fill={SURF} stroke={step.color} strokeWidth="1.3" />
              <text x={step.x + step.w / 2} y="74" fill={step.color} fontSize="11" fontWeight="600" textAnchor="middle" fontFamily="sans-serif">
                {step.title}
              </text>
              <text x={step.x + step.w / 2} y="100" fill={TEXT} fontSize="10" textAnchor="middle" fontFamily="JetBrains Mono">
                {step.sub}
              </text>
              {i < 3 && (
                <line
                  x1={step.x + step.w}
                  y1="87"
                  x2={step.x + step.w + 20}
                  y2="87"
                  stroke={CYAN}
                  strokeWidth="1.8"
                  markerEnd="url(#fit-arrow-cyan)"
                />
              )}
            </g>
          ))}
          <rect x="130" y="146" width="380" height="26" rx="3" fill={ELEV} stroke={AMBER} strokeOpacity="0.5" />
          <text x="320" y="163" fill={AMBER} fontSize="10.5" textAnchor="middle" fontFamily="sans-serif">
            FIT never runs commands for you — your app stays in charge.
          </text>
        </Frame>
      );

    case "adapt":
      return (
        <Frame label="Importing a finished model like Qwen or OpenThaiGPT, shrinking it, and training a tiny LoRA/QLoRA add-on">
          {/* Frozen big base block */}
          <rect x="44" y="34" width="184" height="122" rx="5" fill={SURF} stroke={CYAN} strokeWidth="1.5" />
          <text x="136" y="64" fill={CYAN} fontSize="12" fontWeight="700" textAnchor="middle" fontFamily="sans-serif">
            Ready-Made Brain
          </text>
          <text x="136" y="84" fill={MUTED} fontSize="10" textAnchor="middle" fontFamily="JetBrains Mono">
            OpenThai / Qwen / Llama
          </text>
          <rect x="74" y="100" width="124" height="22" rx="3" fill={ELEV} stroke={CYAN} strokeOpacity="0.5" />
          <text x="136" y="115" fill={TEXT} fontSize="10" textAnchor="middle" fontFamily="JetBrains Mono">
            Frozen in 4-bit (QLoRA)
          </text>
          <text x="136" y="142" fill={MUTED} fontSize="9.5" textAnchor="middle" fontFamily="sans-serif">
            Fits on smaller GPUs
          </text>

          {/* Plus sign */}
          <text x="254" y="102" fill={TEXT} fontSize="24" fontWeight="700" textAnchor="middle" fontFamily="sans-serif">
            +
          </text>

          {/* Tiny trainable LoRA patch */}
          <rect x="280" y="54" width="118" height="82" rx="5" fill={ELEV} stroke={EMERALD} strokeWidth="1.8" />
          <text x="339" y="84" fill={EMERALD} fontSize="12" fontWeight="700" textAnchor="middle" fontFamily="sans-serif">
            Tiny Adapter
          </text>
          <text x="339" y="103" fill={TEXT} fontSize="10" textAnchor="middle" fontFamily="JetBrains Mono">
            LoRA / QLoRA
          </text>
          <text x="339" y="120" fill={MUTED} fontSize="9.5" textAnchor="middle" fontFamily="sans-serif">
            Trains fast!
          </text>

          <line x1="398" y1="95" x2="438" y2="95" stroke={EMERALD} strokeWidth="2" markerEnd="url(#fit-arrow-emerald)" />

          {/* Compress options */}
          <rect x="444" y="34" width="152" height="56" rx="4" fill={SURF} stroke={AMBER} strokeWidth="1.2" />
          <text x="520" y="58" fill={AMBER} fontSize="11.5" fontWeight="600" textAnchor="middle" fontFamily="sans-serif">
            Pruning
          </text>
          <text x="520" y="75" fill={MUTED} fontSize="10" textAnchor="middle" fontFamily="sans-serif">
            Trim extra weight
          </text>

          <rect x="444" y="100" width="152" height="56" rx="4" fill={SURF} stroke={CYAN} strokeWidth="1.2" />
          <text x="520" y="124" fill={CYAN} fontSize="11.5" fontWeight="600" textAnchor="middle" fontFamily="sans-serif">
            QAT (4/8-bit)
          </text>
          <text x="520" y="141" fill={MUTED} fontSize="10" textAnchor="middle" fontFamily="sans-serif">
            Keep accuracy small
          </text>
        </Frame>
      );

    case "cloud":
      return (
        <Frame label="Prepare locally, upload to a private cloud bucket, train on a big rented GPU or TPU, and bring weights home">
          {/* Your PC */}
          <rect x="34" y="48" width="144" height="94" rx="5" fill={SURF} stroke={CYAN} strokeWidth="1.4" />
          <text x="106" y="76" fill={CYAN} fontSize="12" fontWeight="600" textAnchor="middle" fontFamily="sans-serif">
            Your Computer
          </text>
          <text x="106" y="96" fill={MUTED} fontSize="10" textAnchor="middle" fontFamily="sans-serif">
            1. Prepare &amp; test small
          </text>
          <text x="106" y="114" fill={EMERALD} fontSize="10" textAnchor="middle" fontFamily="sans-serif">
            4. Download &amp; chat
          </text>

          {/* Private bucket */}
          <rect x="246" y="48" width="148" height="94" rx="5" fill={SURF} stroke={AMBER} strokeWidth="1.4" />
          <text x="320" y="76" fill={AMBER} fontSize="12" fontWeight="600" textAnchor="middle" fontFamily="sans-serif">
            Private Storage
          </text>
          <text x="320" y="96" fill={MUTED} fontSize="10" textAnchor="middle" fontFamily="sans-serif">
            GCS · HF · Supabase
          </text>
          <text x="320" y="114" fill={MUTED} fontSize="9.5" textAnchor="middle" fontFamily="sans-serif">
            Safe hand-off locker
          </text>

          {/* Cloud GPU/TPU */}
          <rect x="462" y="48" width="144" height="94" rx="5" fill={SURF} stroke={EMERALD} strokeWidth="1.4" />
          <text x="534" y="76" fill={EMERALD} fontSize="12" fontWeight="600" textAnchor="middle" fontFamily="sans-serif">
            Cloud GPU / TPU
          </text>
          <text x="534" y="96" fill={MUTED} fontSize="10" textAnchor="middle" fontFamily="sans-serif">
            Colab · Vast · RunPod
          </text>
          <text x="534" y="114" fill={MUTED} fontSize="9.5" textAnchor="middle" fontFamily="sans-serif">
            Long heavy training
          </text>

          {/* Top arrows (forward) */}
          <path d="M178 72 H242" stroke={CYAN} strokeWidth="2" markerEnd="url(#fit-arrow-cyan)" />
          <path d="M394 72 H458" stroke={AMBER} strokeWidth="2" markerEnd="url(#fit-arrow-amber)" />
          <text x="210" y="64" fill={CYAN} fontSize="9.5" textAnchor="middle" fontFamily="JetBrains Mono">
            upload
          </text>
          <text x="426" y="64" fill={AMBER} fontSize="9.5" textAnchor="middle" fontFamily="JetBrains Mono">
            read
          </text>

          {/* Bottom arrows (return) */}
          <path d="M462 122 H398" stroke={EMERALD} strokeWidth="2" markerEnd="url(#fit-arrow-emerald)" />
          <path d="M246 122 H182" stroke={EMERALD} strokeWidth="2" markerEnd="url(#fit-arrow-emerald)" />
          <text x="426" y="138" fill={EMERALD} fontSize="9.5" textAnchor="middle" fontFamily="JetBrains Mono">
            export
          </text>
          <text x="210" y="138" fill={EMERALD} fontSize="9.5" textAnchor="middle" fontFamily="JetBrains Mono">
            save home
          </text>
        </Frame>
      );

    case "server":
      return (
        <Frame label="An encrypted SSH tunnel connecting your screen directly to a remote Linux GPU server">
          <rect x="40" y="48" width="152" height="94" rx="5" fill={SURF} stroke={CYAN} strokeWidth="1.4" />
          <text x="116" y="82" fill={CYAN} fontSize="12" fontWeight="600" textAnchor="middle" fontFamily="sans-serif">
            Your FIT Screen
          </text>
          <text x="116" y="104" fill={MUTED} fontSize="10" textAnchor="middle" fontFamily="sans-serif">
            Click &amp; steer here
          </text>

          {/* Tunnel pipe */}
          <rect x="212" y="72" width="216" height="46" rx="23" fill={ELEV} stroke={EMERALD} strokeWidth="1.6" />
          <text x="320" y="92" fill={EMERALD} fontSize="11" fontWeight="700" textAnchor="middle" fontFamily="JetBrains Mono">
            SSH Private Tunnel
          </text>
          <text x="320" y="107" fill={MUTED} fontSize="9.5" textAnchor="middle" fontFamily="sans-serif">
            Auto-installs FIT if missing
          </text>

          <rect x="448" y="48" width="152" height="94" rx="5" fill={SURF} stroke={EMERALD} strokeWidth="1.4" />
          <text x="524" y="82" fill={EMERALD} fontSize="12" fontWeight="600" textAnchor="middle" fontFamily="sans-serif">
            Remote Linux GPU
          </text>
          <text x="524" y="104" fill={MUTED} fontSize="10" textAnchor="middle" fontFamily="sans-serif">
            Runs the heavy work
          </text>
        </Frame>
      );

    case "test":
      return (
        <Frame label="Side-by-side scorecard testing Model A and Model B on the exact same hidden questions">
          <rect x="220" y="18" width="200" height="32" rx="4" fill={ELEV} stroke={CYAN} />
          <text x="320" y="38" fill={CYAN} fontSize="11" fontWeight="600" textAnchor="middle" fontFamily="sans-serif">
            Same Hidden Quiz Questions
          </text>
          <path d="M270 50 L170 72 M370 50 L470 72" stroke={LINE} strokeWidth="2" />

          {/* Model A */}
          <rect x="64" y="76" width="212" height="86" rx="4" fill={SURF} stroke={LINE} />
          <text x="170" y="100" fill={MUTED} fontSize="11.5" fontWeight="600" textAnchor="middle" fontFamily="JetBrains Mono">
            Model A (Before)
          </text>
          <rect x="86" y="114" width="168" height="10" rx="2" fill={BG} />
          <rect x="86" y="114" width="96" height="10" rx="2" fill={AMBER} />
          <text x="170" y="144" fill={AMBER} fontSize="11" textAnchor="middle" fontFamily="JetBrains Mono">
            Quiz score: 2.92
          </text>

          {/* Model B */}
          <rect x="364" y="76" width="212" height="86" rx="4" fill={SURF} stroke={EMERALD} strokeWidth="1.5" />
          <text x="470" y="100" fill={EMERALD} fontSize="11.5" fontWeight="600" textAnchor="middle" fontFamily="JetBrains Mono">
            Model B (New) ★
          </text>
          <rect x="386" y="114" width="168" height="10" rx="2" fill={BG} />
          <rect x="386" y="114" width="142" height="10" rx="2" fill={EMERALD} />
          <text x="470" y="144" fill={EMERALD} fontSize="11" textAnchor="middle" fontFamily="JetBrains Mono">
            Quiz score: 2.41 (better!)
          </text>
        </Frame>
      );

    case "storage":
      return (
        <Frame label="A branching timeline of saved model snapshots so originals are never lost">
          <path d="M 96 95 H 270" stroke={CYAN} strokeWidth="2.5" />
          <path d="M 270 95 C 320 95, 320 52, 376 52 H 520" stroke={EMERALD} strokeWidth="2.5" fill="none" />
          <path d="M 270 95 C 320 95, 320 138, 376 138 H 520" stroke={AMBER} strokeWidth="2.5" fill="none" />

          {[
            { cx: 96, cy: 95, title: "Start", sub: "step 0", color: MUTED },
            { cx: 270, cy: 95, title: "Base Copy", sub: "kept safe!", color: CYAN },
            { cx: 446, cy: 52, title: "Chat Branch", sub: "SFT / QLoRA", color: EMERALD },
            { cx: 446, cy: 138, title: "Slim Branch", sub: "Pruned / QAT", color: AMBER },
          ].map((n) => (
            <g key={n.title}>
              <circle cx={n.cx} cy={n.cy} r="10" fill={SURF} stroke={n.color} strokeWidth="2.5" />
              <rect x={n.cx - 56} y={n.cy + 16} width="112" height="34" rx="3" fill={SURF} stroke={LINE} />
              <text x={n.cx} y={n.cy + 31} fill={n.color} fontSize="10.5" fontWeight="600" textAnchor="middle" fontFamily="sans-serif">
                {n.title}
              </text>
              <text x={n.cx} y={n.cy + 44} fill={MUTED} fontSize="9.5" textAnchor="middle" fontFamily="JetBrains Mono">
                {n.sub}
              </text>
            </g>
          ))}
        </Frame>
      );

    case "export":
      return (
        <Frame label="Bundling the model brain and tokenizer dictionary into a portable package for other apps">
          {/* Source pieces */}
          <rect x="48" y="42" width="144" height="44" rx="4" fill={SURF} stroke={CYAN} />
          <text x="120" y="68" fill={CYAN} fontSize="11" textAnchor="middle" fontFamily="JetBrains Mono">
            model.safetensors
          </text>
          <rect x="48" y="102" width="144" height="44" rx="4" fill={SURF} stroke={EMERALD} />
          <text x="120" y="128" fill={EMERALD} fontSize="11" textAnchor="middle" fontFamily="JetBrains Mono">
            tokenizer.json
          </text>

          <path d="M192 64 L250 92 M192 124 L250 98" stroke={CYAN} strokeWidth="2" markerEnd="url(#fit-arrow-cyan)" />

          {/* Export Box */}
          <rect x="256" y="48" width="136" height="94" rx="5" fill={ELEV} stroke={AMBER} strokeWidth="1.5" />
          <text x="324" y="84" fill={AMBER} fontSize="12" fontWeight="700" textAnchor="middle" fontFamily="sans-serif">
            Export Bundle
          </text>
          <text x="324" y="104" fill={TEXT} fontSize="10" textAnchor="middle" fontFamily="JetBrains Mono">
            HF or GGUF
          </text>
          <text x="324" y="122" fill={MUTED} fontSize="9.5" textAnchor="middle" fontFamily="sans-serif">
            Ready to share
          </text>

          <line x1="392" y1="95" x2="444" y2="95" stroke={EMERALD} strokeWidth="2" markerEnd="url(#fit-arrow-emerald)" />

          {/* Apps */}
          {[
            { y: 40, name: "Ollama / LM Studio" },
            { y: 80, name: "vLLM / Transformers" },
            { y: 120, name: "Hugging Face Hub" },
          ].map((app) => (
            <g key={app.name}>
              <rect x="450" y={app.y} width="150" height="30" rx="4" fill={SURF} stroke={LINE} />
              <text x="525" y={app.y + 19} fill={TEXT} fontSize="11" textAnchor="middle" fontFamily="sans-serif">
                {app.name}
              </text>
            </g>
          ))}
        </Frame>
      );

    default:
      return (
        <Frame label="Swapping modular plugins to customize a step while keeping everything else unchanged">
          <rect x="64" y="54" width="144" height="82" rx="4" fill={SURF} stroke={LINE} />
          <text x="136" y="92" fill={TEXT} fontSize="11.5" textAnchor="middle" fontFamily="sans-serif">
            Step A
          </text>
          <text x="136" y="110" fill={MUTED} fontSize="10" textAnchor="middle" fontFamily="sans-serif">
            Unchanged
          </text>

          <rect x="248" y="34" width="144" height="122" rx="4" fill={ELEV} stroke={CYAN} strokeWidth="1.8" strokeDasharray="5 3" />
          <text x="320" y="72" fill={CYAN} fontSize="12" fontWeight="700" textAnchor="middle" fontFamily="sans-serif">
            Swap-in Part
          </text>
          <rect x="268" y="88" width="104" height="24" rx="3" fill={SURF} stroke={EMERALD} />
          <text x="320" y="104" fill={EMERALD} fontSize="10" textAnchor="middle" fontFamily="JetBrains Mono">
            Default / Custom
          </text>
          <text x="320" y="138" fill={MUTED} fontSize="9.5" textAnchor="middle" fontFamily="sans-serif">
            Change 1 at a time
          </text>

          <rect x="432" y="54" width="144" height="82" rx="4" fill={SURF} stroke={LINE} />
          <text x="504" y="92" fill={TEXT} fontSize="11.5" textAnchor="middle" fontFamily="sans-serif">
            Step C
          </text>
          <text x="504" y="110" fill={MUTED} fontSize="10" textAnchor="middle" fontFamily="sans-serif">
            Unchanged
          </text>

          <line x1="208" y1="95" x2="244" y2="95" stroke={CYAN} strokeWidth="2" markerEnd="url(#fit-arrow-cyan)" />
          <line x1="392" y1="95" x2="428" y2="95" stroke={CYAN} strokeWidth="2" markerEnd="url(#fit-arrow-cyan)" />
        </Frame>
      );
  }
}
