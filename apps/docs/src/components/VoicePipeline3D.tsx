import { useEffect, useRef, useState } from "react";
import * as THREE from "three";

type ScenarioId = "speech" | "quietUsb" | "distantVoice" | "quotedKeyword";

interface StageSpec {
  id: string;
  num: string;
  shortTitle: string;
  title: string;
  color: string;
  hex: number;
  kind: "core" | "optional-enhanced";
  summary: string;
  source: string;
  knobs: Array<{ key: string; value: string }>;
}

const STAGES: StageSpec[] = [
  {
    id: "capture",
    num: "01",
    shortTitle: "Capture",
    title: "Audio Capture & Hot-Swap",
    color: "#38bdf8",
    hex: 0x38bdf8,
    kind: "core",
    summary:
      "Captures raw microphone PCM via cpal and resamples 48 kHz / 44.1 kHz / 8 kHz down to 16 kHz mono f32. Automatically recovers Bluetooth HFP↔A2DP drops and hot-swaps OS default input devices every 2 s while idle.",
    source: "crates/perception/src/audio.rs",
    knobs: [
      { key: "stt.inputDevice", value: "null (System Default) or pinned mic" },
      { key: "stt.provider", value: "localWhisper (default) or cloud STT" },
      { key: "Idle hot-swap", value: "2 s probe · releases mic on mute" },
    ],
  },
  {
    id: "dsp",
    num: "02",
    shortTitle: "DSP & AGC",
    title: "Pre-Processing DSP & Continuous AGC",
    color: "#22d3ee",
    hex: 0x22d3ee,
    kind: "core",
    summary:
      "Strips sub-100 Hz fan/AC hum and desk thumps, tracks each microphone's idle room floor via MicLevelTracker, applies an SNR-relative noise gate, and lifts quiet USB/XLR mics by up to +20 dB toward -24 dBFS while keeping silence <= -67 dBFS.",
    source: "crates/dictation-core/src/dsp.rs",
    knobs: [
      { key: "stt.vadThreshold", value: "0.025 (<=0.035 adaptive · >0.035 strict)" },
      { key: "MAX_AGC_GAIN", value: "10.0× (+20 dB) → 0.065 target RMS" },
      { key: "MAX_SILENCE_RMS", value: "0.00045 (-67 dBFS anti-hallucination cap)" },
    ],
  },
  {
    id: "wake",
    num: "03",
    shortTitle: "Wake Gates",
    title: "Always-On Eligibility, Near-Field & Voice Lock",
    color: "#a78bfa",
    hex: 0xa78bfa,
    kind: "optional-enhanced",
    summary:
      "Runs a <2 ms live Accessibility editability check, 90 s AFK & TTS-echo guards, pre-AGC raw SNR/distance filtering, 4-frame Silero VAD continuity (~1 ms CPU, 0% GPU), and optional sub-2 ms Apple Neural Engine Owner Voice Lock.",
    source: "apps/desktop/src-tauri/src/always_on_voice.rs",
    knobs: [
      { key: "stt.alwaysOnVoiceType", value: "true (off = manual ⌥Space only)" },
      { key: "stt.alwaysOnVoiceScope", value: "allEditableInputs | aiAndCodingAppsOnly" },
      { key: "stt.ownerVoiceLockEnabled", value: "false (opt-in · ANE CAM++ 0.38)" },
    ],
  },
  {
    id: "route",
    num: "04",
    shortTitle: "Router",
    title: "Zero-Clip Target Router",
    color: "#60a5fa",
    hex: 0x60a5fa,
    kind: "core",
    summary:
      "Promotes buffered pre-roll audio without reopening CoreAudio and routes output cleanly: HUD PromptBar or Anchor Pill over Tauri IPC (zero focus steal), editable external apps via OS keystrokes, or non-editable apps into Ask HUD.",
    source: "apps/desktop/src-tauri/src/dictation.rs",
    knobs: [
      { key: "PromptBar / Anchor Pill", value: "IPC streaming with sessionGen fencing" },
      { key: "External editable app", value: "OS keystroke injection + app adapter" },
      { key: "Non-editable window", value: "Routes to Ask HUD voice question" },
    ],
  },
  {
    id: "stt",
    num: "05",
    shortTitle: "Whisper",
    title: "Dual-Model Streaming STT & Live Diff",
    color: "#34d399",
    hex: 0x34d399,
    kind: "core",
    summary:
      "Streams fast greedy partials on Metal GPU (base.en/base), polishes pauses & finals with large-v3-turbo-q8_0 (beam 3), biases Whisper with screen & vocab terms, and uses prefix-locked diffing + unified DSP/Silero speech detection.",
    source: "crates/dictation-core/src/engine.rs",
    knobs: [
      { key: "stt.model", value: "large-v3-turbo-q8_0" },
      { key: "stt.streamingModel", value: "null (Auto Dual-Model) | 'same'" },
      { key: "stt.useScreenContextPrompt", value: "true · beam size 3 on final pass" },
    ],
  },
  {
    id: "text",
    num: "06",
    shortTitle: "Text Polish",
    title: "Deterministic Cleanup & Optional Smart Polish",
    color: "#fbbf24",
    hex: 0xfbbf24,
    kind: "optional-enhanced",
    summary:
      "Strips standalone hesitation fillers (um, uh, er, hmm) and applies custom vocabulary + phonetic aliases in <1 ms. Optional confidence-gated Smart Polish runs an LLM pass only when Whisper token confidence drops.",
    source: "crates/dictation-core/src/text_pipeline.rs",
    knobs: [
      { key: "stt.removeFillerWords", value: "true (<1 ms deterministic)" },
      { key: "stt.customVocabulary", value: "'Term' or 'Term = alias1 | alias2'" },
      { key: "stt.smartPolish", value: "false (opt-in confidence-gated LLM)" },
    ],
  },
  {
    id: "submit",
    num: "07",
    shortTitle: "End-of-Turn",
    title: "Smart Turn, Keywords & Switch-to-Submit",
    color: "#fb7185",
    hex: 0xfb7185,
    kind: "core",
    summary:
      "Submits hands-free via Smart Turn acoustic prosody + syntactic closure countdowns, Switch-to-Submit ('Fire & Walk Away') on app/pane switch, or spoken keywords ('submit' / 'send') protected by quoting & grammar guards.",
    source: "crates/dictation-core/src/turn_detector.rs",
    knobs: [
      { key: "stt.dictationAutoSubmitMode", value: "timed | switchOnly (zero timer cutoffs)" },
      { key: "stt.autoSubmitAccelerateOnSwitch", value: "true (background pane/PID Enter)" },
      { key: "stt.askSendKeyword", value: "'submit, send, send it' (250 ms quiet tail)" },
    ],
  },
];

const SCENARIOS: Array<{
  id: ScenarioId;
  label: string;
  caption: string;
  stopAtStage: number | null;
}> = [
  {
    id: "speech",
    label: "Close-Mic Speech",
    caption:
      "Clean close-mic audio clears every gate, streams live Metal Whisper partials, and submits smoothly at Stage 07.",
    stopAtStage: null,
  },
  {
    id: "quietUsb",
    label: "Quiet USB Mic (+20 dB)",
    caption:
      "Low-gain USB/XLR audio (~0.005 RMS) enters tiny at Stage 01, lifts smoothly in Stage 02 DSP/AGC, and wakes on the first syllable.",
    stopAtStage: null,
  },
  {
    id: "distantVoice",
    label: "Distant Voice / Bleed",
    caption:
      "Across-the-room speech or speaker bleed is deflected at Stage 03 by pre-AGC near-field SNR & Voice Lock — Metal GPU stays asleep.",
    stopAtStage: 2,
  },
  {
    id: "quotedKeyword",
    label: 'Quoting "say submit"',
    caption:
      'Speech reaches Stage 07, where the quoting & grammar guard detects "say" before "submit" and keeps typing without firing Enter.',
    stopAtStage: 6,
  },
];

function createStageLabelTexture(stage: StageSpec): THREE.CanvasTexture {
  const canvas = document.createElement("canvas");
  canvas.width = 512;
  canvas.height = 176;
  const ctx = canvas.getContext("2d");
  if (ctx) {
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    // Subtle dark glass pill
    ctx.fillStyle = "rgba(7, 12, 24, 0.88)";
    ctx.beginPath();
    if (typeof ctx.roundRect === "function") {
      ctx.roundRect(14, 14, 484, 148, 26);
    } else {
      ctx.rect(14, 14, 484, 148);
    }
    ctx.fill();

    // Colored crisp border
    ctx.strokeStyle = stage.color;
    ctx.lineWidth = 4;
    ctx.stroke();

    // Left accent dot
    ctx.fillStyle = stage.color;
    ctx.beginPath();
    ctx.arc(54, 60, 9, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = stage.color;
    ctx.font = "700 30px 'JetBrains Mono', ui-monospace, monospace";
    ctx.fillText(`STAGE ${stage.num}`, 78, 70);

    ctx.fillStyle = "#f8fafc";
    ctx.font = "700 46px Inter, -apple-system, BlinkMacSystemFont, sans-serif";
    ctx.fillText(stage.shortTitle, 44, 130);
  }
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.needsUpdate = true;
  return tex;
}

export default function VoicePipeline3D() {
  const mountRef = useRef<HTMLDivElement | null>(null);
  const [selectedIdx, setSelectedIdx] = useState<number>(2);
  const [scenario, setScenario] = useState<ScenarioId>("speech");
  const [voiceLockOn, setVoiceLockOn] = useState<boolean>(true);
  const [smartPolishOn, setSmartPolishOn] = useState<boolean>(false);
  const [switchOnly, setSwitchOnly] = useState<boolean>(false);
  const [webglError, setWebglError] = useState<boolean>(false);

  const stateRef = useRef({
    selectedIdx,
    scenario,
    voiceLockOn,
    smartPolishOn,
    switchOnly,
    yaw: 0.08,
    pitch: 0.28,
    resetRequested: false,
  });

  stateRef.current.selectedIdx = selectedIdx;
  stateRef.current.scenario = scenario;
  stateRef.current.voiceLockOn = voiceLockOn;
  stateRef.current.smartPolishOn = smartPolishOn;
  stateRef.current.switchOnly = switchOnly;

  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    } catch {
      setWebglError(true);
      return;
    }

    const width = container.clientWidth || 840;
    const height = 410;
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(width, height);
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.22;
    container.innerHTML = "";
    container.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    scene.fog = new THREE.FogExp2(0x060b16, 0.026);

    const camera = new THREE.PerspectiveCamera(39, width / height, 0.1, 100);
    camera.position.set(2.8, 3.3, 14.5);

    // Rich studio HUD lighting
    const ambient = new THREE.AmbientLight(0xdbeafe, 1.15);
    scene.add(ambient);
    const keyLight = new THREE.DirectionalLight(0x7dd3fc, 2.0);
    keyLight.position.set(7, 11, 9);
    scene.add(keyLight);
    const fillLight = new THREE.PointLight(0x34d399, 2.0, 28);
    fillLight.position.set(8, 2.5, 4);
    scene.add(fillLight);
    const rimLight = new THREE.PointLight(0xa78bfa, 2.4, 28);
    rimLight.position.set(-8, 4, -5);
    scene.add(rimLight);

    // Subtle HUD floor grid
    const grid = new THREE.GridHelper(34, 34, 0x1e3a5f, 0x0c182c);
    grid.position.y = -2.2;
    scene.add(grid);

    // Ambient floating depth particles
    const STAR_COUNT = 120;
    const starPositions = new Float32Array(STAR_COUNT * 3);
    for (let i = 0; i < STAR_COUNT; i++) {
      starPositions[i * 3] = (Math.random() - 0.5) * 32;
      starPositions[i * 3 + 1] = (Math.random() - 0.3) * 9;
      starPositions[i * 3 + 2] = (Math.random() - 0.5) * 18 - 2;
    }
    const starGeo = new THREE.BufferGeometry();
    starGeo.setAttribute("position", new THREE.BufferAttribute(starPositions, 3));
    const starMat = new THREE.PointsMaterial({
      color: 0x7dd3fc,
      size: 0.06,
      transparent: true,
      opacity: 0.38,
    });
    const stars = new THREE.Points(starGeo, starMat);
    scene.add(stars);

    const spacing = 2.35;
    const startX = -((STAGES.length - 1) * spacing) / 2;

    // Dual illuminated bus rails connecting all 7 stages
    const railLength = spacing * (STAGES.length - 1) + 1.8;
    const railGeo = new THREE.CylinderGeometry(0.025, 0.025, railLength, 12);
    railGeo.rotateZ(Math.PI / 2);
    const railMat = new THREE.MeshStandardMaterial({
      color: 0x38bdf8,
      emissive: 0x0284c7,
      emissiveIntensity: 0.9,
      transparent: true,
      opacity: 0.5,
    });
    [-0.65, 0.65].forEach((zPos) => {
      const rail = new THREE.Mesh(railGeo, railMat);
      rail.position.set(0, -1.78, zPos);
      scene.add(rail);
    });

    // Build interactive 3D glass stage planes
    const stageMeshes: THREE.Mesh[] = [];
    const stageFrames: THREE.LineSegments[] = [];
    const stageRings: THREE.Mesh[] = [];
    const stageTextures: THREE.CanvasTexture[] = [];

    STAGES.forEach((stage, idx) => {
      const x = startX + idx * spacing;
      const group = new THREE.Group();
      group.position.set(x, 0, 0);

      // Translucent glass plane
      const planeGeo = new THREE.BoxGeometry(0.22, 2.75, 2.45);
      const planeMat = new THREE.MeshPhysicalMaterial({
        color: stage.hex,
        emissive: stage.hex,
        emissiveIntensity: 0.18,
        transparent: true,
        opacity: 0.22,
        roughness: 0.18,
        metalness: 0.12,
      });
      const plane = new THREE.Mesh(planeGeo, planeMat);
      plane.userData = { stageIdx: idx };
      group.add(plane);
      stageMeshes.push(plane);

      // Glowing wireframe border
      const edges = new THREE.EdgesGeometry(planeGeo);
      const lineMat = new THREE.LineBasicMaterial({
        color: stage.hex,
        transparent: true,
        opacity: 0.85,
      });
      const frame = new THREE.LineSegments(edges, lineMat);
      group.add(frame);
      stageFrames.push(frame);

      // Pedestal glowing ring on floor grid
      const ringGeo = new THREE.RingGeometry(0.42, 0.58, 36);
      ringGeo.rotateX(-Math.PI / 2);
      const ringMat = new THREE.MeshBasicMaterial({
        color: stage.hex,
        transparent: true,
        opacity: 0.45,
        side: THREE.DoubleSide,
      });
      const ring = new THREE.Mesh(ringGeo, ringMat);
      ring.position.y = -2.17;
      group.add(ring);
      stageRings.push(ring);

      // Floating high-DPI stage badge above plane
      const labelTex = createStageLabelTexture(stage);
      stageTextures.push(labelTex);
      const labelMat = new THREE.SpriteMaterial({
        map: labelTex,
        transparent: true,
      });
      const sprite = new THREE.Sprite(labelMat);
      sprite.position.set(0, 2.04, 0);
      sprite.scale.set(1.92, 0.66, 1);
      group.add(sprite);

      scene.add(group);
    });

    // Optional module halos: Owner Voice Lock (Stage 03) + Smart Polish (Stage 06) + Switch-Only beacon (Stage 07)
    const shieldGeo = new THREE.TorusGeometry(1.48, 0.042, 16, 56);
    shieldGeo.rotateY(Math.PI / 2);
    const voiceLockShield = new THREE.Mesh(
      shieldGeo,
      new THREE.MeshStandardMaterial({
        color: 0xc084fc,
        emissive: 0xa855f7,
        emissiveIntensity: 1.0,
        transparent: true,
        opacity: 0.88,
      })
    );
    voiceLockShield.position.set(startX + 2 * spacing, 0, 0);
    scene.add(voiceLockShield);

    const polishHalo = new THREE.Mesh(
      shieldGeo,
      new THREE.MeshStandardMaterial({
        color: 0xfbbf24,
        emissive: 0xf59e0b,
        emissiveIntensity: 0.95,
        transparent: true,
        opacity: 0.88,
      })
    );
    polishHalo.position.set(startX + 5 * spacing, 0, 0);
    scene.add(polishHalo);

    const submitRing = new THREE.Mesh(
      shieldGeo,
      new THREE.MeshStandardMaterial({
        color: 0xfb7185,
        emissive: 0xf43f5e,
        emissiveIntensity: 0.9,
        transparent: true,
        opacity: 0.75,
      })
    );
    submitRing.position.set(startX + 6 * spacing, 0, 0);
    scene.add(submitRing);

    // Animated 3D audio signal waveform ribbon
    const WAVE_POINTS = 180;
    const wavePositions = new Float32Array(WAVE_POINTS * 3);
    const waveColors = new Float32Array(WAVE_POINTS * 3);
    const waveGeo = new THREE.BufferGeometry();
    waveGeo.setAttribute("position", new THREE.BufferAttribute(wavePositions, 3));
    waveGeo.setAttribute("color", new THREE.BufferAttribute(waveColors, 3));
    const waveMat = new THREE.LineBasicMaterial({
      vertexColors: true,
      transparent: true,
      opacity: 0.98,
    });
    const waveLine = new THREE.Line(waveGeo, waveMat);
    scene.add(waveLine);

    // Glowing audio-packet spheres streaming through the pipeline
    const PACKET_COUNT = 28;
    const packetGeo = new THREE.SphereGeometry(0.115, 16, 16);
    const packets: Array<{
      mesh: THREE.Mesh;
      phase: number;
      zOffset: number;
    }> = [];
    for (let i = 0; i < PACKET_COUNT; i++) {
      const mat = new THREE.MeshStandardMaterial({
        color: 0x38bdf8,
        emissive: 0x38bdf8,
        emissiveIntensity: 1.5,
      });
      const mesh = new THREE.Mesh(packetGeo, mat);
      scene.add(mesh);
      packets.push({
        mesh,
        phase: i / PACKET_COUNT,
        zOffset: Math.sin(i * 1.9) * 0.42,
      });
    }

    // Pointer interaction: drag to orbit, click to select stage
    const raycaster = new THREE.Raycaster();
    const pointer = new THREE.Vector2();
    let dragging = false;
    let moved = false;
    let lastX = 0;
    let lastY = 0;

    const onPointerDown = (e: PointerEvent) => {
      dragging = true;
      moved = false;
      lastX = e.clientX;
      lastY = e.clientY;
      renderer.domElement.style.cursor = "grabbing";
    };

    const onPointerMove = (e: PointerEvent) => {
      if (!dragging) return;
      const dx = e.clientX - lastX;
      const dy = e.clientY - lastY;
      if (Math.abs(dx) > 3 || Math.abs(dy) > 3) moved = true;
      stateRef.current.yaw = THREE.MathUtils.clamp(
        stateRef.current.yaw - dx * 0.0055,
        -0.95,
        0.95
      );
      stateRef.current.pitch = THREE.MathUtils.clamp(
        stateRef.current.pitch + dy * 0.004,
        0.05,
        0.62
      );
      lastX = e.clientX;
      lastY = e.clientY;
    };

    const onPointerUp = (e: PointerEvent) => {
      const wasClick = dragging && !moved;
      dragging = false;
      renderer.domElement.style.cursor = "grab";
      if (!wasClick) return;
      const rect = renderer.domElement.getBoundingClientRect();
      pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
      raycaster.setFromCamera(pointer, camera);
      const hits = raycaster.intersectObjects(stageMeshes, false);
      if (hits.length > 0) {
        const idx = hits[0].object.userData.stageIdx;
        if (typeof idx === "number") {
          setSelectedIdx(idx);
        }
      }
    };

    renderer.domElement.style.cursor = "grab";
    renderer.domElement.addEventListener("pointerdown", onPointerDown);
    window.addEventListener("pointermove", onPointerMove);
    window.addEventListener("pointerup", onPointerUp);

    const onResize = () => {
      const nextW = container.clientWidth || 840;
      camera.aspect = nextW / height;
      camera.updateProjectionMatrix();
      renderer.setSize(nextW, height);
    };
    window.addEventListener("resize", onResize);

    // Smooth camera focus state
    const lookTarget = new THREE.Vector3(0, 0.15, 0);
    const desiredLook = new THREE.Vector3(0, 0.15, 0);
    const colorSky = new THREE.Color(0x38bdf8);
    const colorEmerald = new THREE.Color(0x34d399);
    const colorAmber = new THREE.Color(0xfbbf24);
    const colorRose = new THREE.Color(0xfb7185);
    const tmpColor = new THREE.Color();

    let rafId = 0;
    const clock = new THREE.Clock();

    const animate = () => {
      rafId = requestAnimationFrame(animate);
      const t = clock.getElapsedTime();
      const s = stateRef.current;

      if (s.resetRequested) {
        s.yaw = 0.08;
        s.pitch = 0.28;
        s.resetRequested = false;
      }

      // Gently frame selected stage while keeping all 7 planes comfortably in view
      const focusX = (startX + s.selectedIdx * spacing) * 0.22;
      desiredLook.set(focusX, 0.18, 0);
      lookTarget.lerp(desiredLook, 0.06);

      const radius = 16.2;
      const targetCamX = lookTarget.x + Math.sin(s.yaw) * radius;
      const targetCamY = 1.45 + Math.sin(s.pitch) * 6.4;
      const targetCamZ = Math.cos(s.yaw) * radius;
      camera.position.x = THREE.MathUtils.lerp(camera.position.x, targetCamX, 0.08);
      camera.position.y = THREE.MathUtils.lerp(camera.position.y, targetCamY, 0.08);
      camera.position.z = THREE.MathUtils.lerp(camera.position.z, targetCamZ, 0.08);
      camera.lookAt(lookTarget);

      stars.rotation.y = t * 0.015;

      // Update stage highlight states
      stageMeshes.forEach((mesh, idx) => {
        const mat = mesh.material as THREE.MeshPhysicalMaterial;
        const isSelected = idx === s.selectedIdx;
        const isDeflectStage =
          (s.scenario === "distantVoice" && idx === 2) ||
          (s.scenario === "quotedKeyword" && idx === 6);
        const pulse = isDeflectStage ? 0.28 + 0.2 * Math.sin(t * 7.5) : 0;
        mat.opacity = isSelected ? 0.44 : 0.2;
        mat.emissiveIntensity = (isSelected ? 0.52 : 0.15) + pulse;

        const scaleY = isSelected ? 1.09 : 1.0;
        mesh.scale.y = THREE.MathUtils.lerp(mesh.scale.y, scaleY, 0.12);
        stageFrames[idx].scale.y = mesh.scale.y;

        const ringMat = stageRings[idx].material as THREE.MeshBasicMaterial;
        ringMat.opacity = isSelected ? 0.95 : 0.3;
      });

      // Toggle optional 3D shields smoothly
      voiceLockShield.visible = s.voiceLockOn;
      voiceLockShield.rotation.x = t * 0.7;
      polishHalo.visible = s.smartPolishOn;
      polishHalo.rotation.x = -t * 0.8;
      submitRing.visible = !s.switchOnly;
      submitRing.rotation.x = t * 0.45;

      // Update live 3D audio waveform
      const xMin = startX - 1.6;
      const xMax = startX + (STAGES.length - 1) * spacing + 1.6;
      const wakeX = startX + 2 * spacing;
      const dspX = startX + 1 * spacing;
      const submitX = startX + 6 * spacing;

      const posAttr = waveGeo.getAttribute("position") as THREE.BufferAttribute;
      const colAttr = waveGeo.getAttribute("color") as THREE.BufferAttribute;
      for (let i = 0; i < WAVE_POINTS; i++) {
        const u = i / (WAVE_POINTS - 1);
        const x = THREE.MathUtils.lerp(xMin, xMax, u);
        let amp = 0.55;
        if (s.scenario === "quietUsb") {
          amp =
            x < dspX
              ? 0.1
              : THREE.MathUtils.lerp(0.1, 0.6, Math.min(1, (x - dspX) / 1.35));
        } else if (s.scenario === "distantVoice") {
          amp = x <= wakeX ? 0.26 : 0.015;
        } else if (s.scenario === "quotedKeyword") {
          amp = x <= submitX ? 0.5 : 0.07;
        }
        const y =
          Math.sin(x * 2.1 - t * 5.2) * amp +
          Math.sin(x * 4.7 - t * 8.1) * amp * 0.35;
        const z = Math.cos(x * 1.4 - t * 3.2) * amp * 0.32;
        posAttr.setXYZ(i, x, y, z);

        if (s.scenario === "distantVoice" && x > wakeX - 0.3) {
          tmpColor.copy(colorRose);
        } else if (s.scenario === "quotedKeyword" && x > submitX - 0.5) {
          tmpColor.copy(colorAmber);
        } else if (x > dspX && s.scenario === "quietUsb") {
          tmpColor.copy(colorEmerald);
        } else {
          tmpColor.copy(colorSky).lerp(colorEmerald, u);
        }
        colAttr.setXYZ(i, tmpColor.r, tmpColor.g, tmpColor.b);
      }
      posAttr.needsUpdate = true;
      colAttr.needsUpdate = true;

      // Update streaming packets
      packets.forEach((p) => {
        const u = (p.phase + t * 0.13) % 1;
        let x = THREE.MathUtils.lerp(xMin, xMax, u);
        let y = Math.sin(x * 1.8 - t * 4.5) * 0.36;
        let z = p.zOffset;
        let scale = 1;
        const mat = p.mesh.material as THREE.MeshStandardMaterial;

        if (s.scenario === "distantVoice" && x > wakeX - 0.15) {
          const over = x - (wakeX - 0.15);
          x = wakeX - 0.15 - over * 0.35;
          y += over * 0.68;
          scale = Math.max(0.01, 1 - over * 0.55);
          mat.color.copy(colorRose);
          mat.emissive.copy(colorRose);
        } else if (s.scenario === "quotedKeyword" && x > submitX - 0.15) {
          const over = x - (submitX - 0.15);
          x = submitX - 0.15 + over * 0.2;
          y -= over * 0.42;
          scale = Math.max(0.01, 1 - over * 0.6);
          mat.color.copy(colorAmber);
          mat.emissive.copy(colorAmber);
        } else if (s.scenario === "quietUsb") {
          scale = x < dspX ? 0.52 : 1.08;
          mat.color.copy(x < dspX ? colorSky : colorEmerald);
          mat.emissive.copy(x < dspX ? colorSky : colorEmerald);
        } else {
          const c = tmpColor.copy(colorSky).lerp(colorEmerald, u);
          mat.color.copy(c);
          mat.emissive.copy(c);
        }
        p.mesh.position.set(x, y, z);
        p.mesh.scale.setScalar(scale);
      });

      renderer.render(scene, camera);
    };

    animate();

    return () => {
      cancelAnimationFrame(rafId);
      renderer.domElement.removeEventListener("pointerdown", onPointerDown);
      window.removeEventListener("pointermove", onPointerMove);
      window.removeEventListener("pointerup", onPointerUp);
      window.removeEventListener("resize", onResize);
      stageTextures.forEach((tex) => tex.dispose());
      renderer.dispose();
    };
  }, []);

  const activeStage = STAGES[selectedIdx];
  const activeScenario = SCENARIOS.find((sc) => sc.id === scenario) ?? SCENARIOS[0];

  return (
    <div className="hud-viz-shell not-content">
      <div className="hud-viz-toolbar">
        <div className="hud-viz-toolbar-row">
          <div className="hud-viz-group">
            <span className="hud-viz-label">Scenario</span>
            {SCENARIOS.map((sc) => (
              <button
                key={sc.id}
                type="button"
                className="hud-viz-pill"
                data-active={scenario === sc.id}
                onClick={() => {
                  setScenario(sc.id);
                  if (sc.stopAtStage !== null) {
                    setSelectedIdx(sc.stopAtStage);
                  } else if (sc.id === "quietUsb") {
                    setSelectedIdx(1);
                  }
                }}
              >
                {sc.label}
              </button>
            ))}
          </div>
          <button
            type="button"
            className="hud-viz-pill"
            onClick={() => {
              stateRef.current.resetRequested = true;
            }}
          >
            Reset Camera
          </button>
        </div>

        <div className="hud-viz-toolbar-row">
          <div className="hud-viz-group">
            <span className="hud-viz-label">Modules</span>
            <button
              type="button"
              className="hud-viz-pill"
              data-tone="purple"
              data-active={voiceLockOn}
              onClick={() => setVoiceLockOn((v) => !v)}
            >
              <span className="hud-viz-dot" aria-hidden="true" />
              Owner Voice Lock
            </button>
            <button
              type="button"
              className="hud-viz-pill"
              data-tone="emerald"
              data-active={smartPolishOn}
              onClick={() => setSmartPolishOn((v) => !v)}
            >
              <span className="hud-viz-dot" aria-hidden="true" />
              Smart Polish LLM
            </button>
            <button
              type="button"
              className="hud-viz-pill"
              data-active={switchOnly}
              onClick={() => setSwitchOnly((v) => !v)}
            >
              <span className="hud-viz-dot" aria-hidden="true" />
              {switchOnly ? "Mode: Switch-Only" : "Mode: Timed Ring + Switch"}
            </button>
          </div>
        </div>
      </div>

      {webglError ? (
        <div style={{ padding: "2rem", textAlign: "center", color: "#94a3b8" }}>
          WebGL is unavailable in this browser context. Use the stage selector below to inspect
          every stage of the 7-stage voice pipeline.
        </div>
      ) : (
        <div
          style={{
            position: "relative",
            background:
              "radial-gradient(ellipse 75% 70% at 50% 42%, rgba(20, 38, 68, 0.55), rgba(5, 8, 16, 0.96))",
          }}
        >
          <div
            ref={mountRef}
            style={{ width: "100%", height: "410px", display: "block" }}
            aria-label="Interactive Three.js 3D Voice Pipeline diagram"
          />
          <div
            style={{
              position: "absolute",
              left: "14px",
              right: "14px",
              bottom: "12px",
              display: "flex",
              flexWrap: "wrap",
              alignItems: "center",
              justifyContent: "space-between",
              gap: "0.5rem",
              padding: "0.45rem 0.78rem",
              borderRadius: "10px",
              background: "rgba(5, 9, 18, 0.82)",
              backdropFilter: "blur(10px)",
              border: "1px solid rgba(255, 255, 255, 0.09)",
              pointerEvents: "none",
              fontSize: "0.75rem",
              color: "#cbd5e1",
            }}
          >
            <span>{activeScenario.caption}</span>
            <span style={{ color: "#64748b", fontSize: "0.7rem", whiteSpace: "nowrap" }}>
              Drag to orbit · Click any 3D plane
            </span>
          </div>
        </div>
      )}

      <div className="hud-viz-stage-bar">
        {STAGES.map((stage, idx) => (
          <button
            key={stage.id}
            type="button"
            className="hud-stage-tab"
            data-active={selectedIdx === idx}
            style={{ "--stage-color": stage.color } as React.CSSProperties}
            onClick={() => setSelectedIdx(idx)}
          >
            <span className="hud-stage-tab-num">STAGE {stage.num}</span>
            <span className="hud-stage-tab-name">{stage.shortTitle}</span>
          </button>
        ))}
      </div>

      <div className="hud-viz-inspector">
        <div>
          <div
            style={{
              display: "flex",
              flexWrap: "wrap",
              alignItems: "center",
              gap: "0.45rem",
              marginBottom: "0.5rem",
            }}
          >
            <span
              className="hud-viz-badge"
              style={{ borderColor: activeStage.color, color: activeStage.color }}
            >
              Stage {activeStage.num}
            </span>
            <span className="hud-viz-badge">
              {activeStage.kind === "core" ? "Always-On Core" : "Core + Opt-In Module"}
            </span>
            <code
              style={{
                fontSize: "0.72rem",
                color: "#94a3b8",
                background: "rgba(255,255,255,0.04)",
                padding: "0.15rem 0.45rem",
                borderRadius: "6px",
                border: "1px solid rgba(255,255,255,0.08)",
              }}
            >
              {activeStage.source}
            </code>
          </div>
          <h3
            style={{
              margin: "0 0 0.4rem",
              fontSize: "1.08rem",
              fontWeight: 700,
              color: "#f8fafc",
            }}
          >
            {activeStage.title}
          </h3>
          <p
            style={{
              margin: 0,
              fontSize: "0.86rem",
              lineHeight: 1.6,
              color: "#cbd5e1",
            }}
          >
            {activeStage.summary}
          </p>
        </div>

        <div className="hud-viz-knobs">
          <span className="hud-viz-label">Degrees of Freedom</span>
          {activeStage.knobs.map((k) => (
            <div className="hud-viz-knob" key={k.key}>
              <code>{k.key}</code>
              <span>{k.value}</span>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
