/* ============================================================================
 * RM65 Bottle Grasp Studio — Frontend Console Controller (Vanilla ES6+)
 * Zero emojis, zero external frameworks, full keyboard & ARIA support
 * ============================================================================ */
(() => {
  "use strict";

  const FINGER_META = [
    { idx: 0, short: "ch0 拇指尖", full: "拇指小关节 Flex", maxMa: 650 },
    { idx: 1, short: "ch1 拇指根", full: "拇指大关节 Aux", maxMa: 480 },
    { idx: 2, short: "ch2 食指", full: "食指 Index", maxMa: 650 },
    { idx: 3, short: "ch3 中指", full: "中指 Middle", maxMa: 650 },
    { idx: 4, short: "ch4 无名指", full: "无名指 Ring", maxMa: 650 },
    { idx: 5, short: "ch5 小指", full: "小指 Pinky", maxMa: 650 },
  ];

  const STAGE_LIST = [
    "PREP_THUMB_AUX_MAX",
    "LOCATE_BOTTLE",
    "PRE_APPROACH",
    "ENVELOP_APPROACH",
    "PROPRIOCEPTIVE_WRAP",
    "LIFT_VERIFY",
  ];

  const ui = {
    activeTab: "arm",
    jogStepMm: 15,
    jogYawDeg: 8,
    overviewOpen: false,
    draggingJoints: false,
    draggingForce: false,
    draggingPos: false,
    draggingSpeed: false,
    lastState: null,
    pollTimer: null,
    modalOpener: null,
  };

  const $ = (id) => document.getElementById(id);

  // -------------------- API Helper & Toasts --------------------
  async function apiPost(path, payload = {}) {
    try {
      const resp = await fetch(path, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await resp.json().catch(() => ({ ok: false, error: `HTTP ${resp.status}` }));
      if (!resp.ok || data.ok === false) {
        showToast(data.error || `请求失败 (${resp.status})`, "error");
      }
      return data;
    } catch (err) {
      showToast(`通信异常: ${err.message}`, "error");
      return { ok: false, error: String(err) };
    }
  }

  function showToast(msg, level = "info") {
    const container = $("toast-container");
    if (!container) return;
    const el = document.createElement("div");
    el.className = `toast ${level}`;
    el.textContent = msg;
    container.appendChild(el);
    window.setTimeout(() => {
      if (el.parentNode) el.parentNode.removeChild(el);
    }, 3600);
  }

  // -------------------- Dynamic Slider & Meter Builders --------------------
  function buildJointSliders() {
    const host = $("joint-sliders");
    host.innerHTML = "";
    const defaults = [
      [-175, 175],
      [-127, 127],
      [-132, 132],
      [-175, 175],
      [-125, 125],
      [-170, 170],
    ];
    for (let i = 0; i < 6; i++) {
      const row = document.createElement("div");
      row.className = "slider-row";

      const lbl = document.createElement("label");
      lbl.className = "slider-label mono";
      lbl.htmlFor = `slider-j${i}`;
      const nameSpan = document.createElement("span");
      nameSpan.textContent = `J${i + 1}`;
      const limSpan = document.createElement("span");
      limSpan.className = "slider-limit";
      limSpan.id = `lim-j${i}`;
      limSpan.textContent = `[${defaults[i][0]}, ${defaults[i][1]}]`;
      lbl.appendChild(nameSpan);
      lbl.appendChild(limSpan);

      const rng = document.createElement("input");
      rng.type = "range";
      rng.id = `slider-j${i}`;
      rng.min = String(defaults[i][0]);
      rng.max = String(defaults[i][1]);
      rng.step = "0.5";
      rng.value = "0";
      rng.addEventListener("pointerdown", () => { ui.draggingJoints = true; });
      rng.addEventListener("pointerup", () => { ui.draggingJoints = false; });
      rng.addEventListener("input", () => {
        $(`val-j${i}`).textContent = `${Number(rng.value).toFixed(1)}°`;
      });

      const val = document.createElement("span");
      val.className = "slider-val mono";
      val.id = `val-j${i}`;
      val.textContent = "0.0°";

      row.appendChild(lbl);
      row.appendChild(rng);
      row.appendChild(val);
      host.appendChild(row);
    }
  }

  function buildForceSliders() {
    const host = $("force-sliders");
    host.innerHTML = "";
    const initVals = [240, 280, 280, 280, 240, 200];
    FINGER_META.forEach((f) => {
      const row = document.createElement("div");
      row.className = "slider-row compact-label";

      const lbl = document.createElement("label");
      lbl.className = "slider-label";
      lbl.htmlFor = `slider-frc-${f.idx}`;
      lbl.textContent = f.short;
      const lim = document.createElement("span");
      lim.className = "slider-limit mono";
      lim.textContent = `MAX ${f.maxMa}mA`;
      lbl.appendChild(lim);

      const rng = document.createElement("input");
      rng.type = "range";
      rng.className = "range-amber";
      rng.id = `slider-frc-${f.idx}`;
      rng.min = "0";
      rng.max = String(f.maxMa);
      rng.step = "10";
      rng.value = String(initVals[f.idx]);
      rng.addEventListener("pointerdown", () => { ui.draggingForce = true; });
      rng.addEventListener("pointerup", () => { ui.draggingForce = false; });
      rng.addEventListener("input", () => {
        $(`val-frc-${f.idx}`).textContent = `${rng.value}mA`;
      });

      const val = document.createElement("span");
      val.className = "slider-val mono";
      val.id = `val-frc-${f.idx}`;
      val.textContent = `${initVals[f.idx]}mA`;

      row.appendChild(lbl);
      row.appendChild(rng);
      row.appendChild(val);
      host.appendChild(row);
    });
  }

  function buildCurrentMeters() {
    const host = $("current-meters");
    host.innerHTML = "";
    FINGER_META.forEach((f) => {
      const row = document.createElement("div");
      row.className = "meter-row";

      const name = document.createElement("span");
      name.className = "mono";
      name.textContent = f.short;

      const track = document.createElement("div");
      track.className = "progress-track";
      const fill = document.createElement("div");
      fill.className = "progress-fill info";
      fill.id = `meter-bar-${f.idx}`;
      fill.style.width = "0%";
      track.appendChild(fill);

      const val = document.createElement("span");
      val.className = "mono";
      val.style.textAlign = "right";
      val.id = `meter-val-${f.idx}`;
      val.textContent = "0 mA";

      const chip = document.createElement("span");
      chip.className = "contact-chip";
      chip.id = `meter-contact-${f.idx}`;
      chip.textContent = "空闲";

      row.appendChild(name);
      row.appendChild(track);
      row.appendChild(val);
      row.appendChild(chip);
      host.appendChild(row);
    });
  }

  function buildPositionSliders() {
    const host = $("pos-sliders");
    host.innerHTML = "";
    const initPos = [60, 900, 60, 60, 60, 60];
    FINGER_META.forEach((f) => {
      const row = document.createElement("div");
      row.className = "slider-row compact-label";

      const lbl = document.createElement("label");
      lbl.className = "slider-label";
      lbl.htmlFor = `slider-pos-${f.idx}`;
      lbl.textContent = f.short;

      const rng = document.createElement("input");
      rng.type = "range";
      rng.className = "range-emerald";
      rng.id = `slider-pos-${f.idx}`;
      rng.min = "55";
      rng.max = "950";
      rng.step = "5";
      rng.value = String(initPos[f.idx]);
      rng.addEventListener("pointerdown", () => { ui.draggingPos = true; });
      rng.addEventListener("pointerup", () => { ui.draggingPos = false; });
      rng.addEventListener("input", () => {
        $(`val-pos-${f.idx}`).textContent = rng.value;
      });
      rng.addEventListener("change", async () => {
        ui.draggingPos = false;
        const res = await apiPost("/api/hand/single", {
          finger_idx: f.idx,
          pos: Number(rng.value),
          time_ms: 400,
        });
        if (res.ok) showToast(`${f.short} -> 位置 ${rng.value}`, "info");
      });

      const val = document.createElement("span");
      val.className = "slider-val mono";
      val.id = `val-pos-${f.idx}`;
      val.textContent = String(initPos[f.idx]);

      row.appendChild(lbl);
      row.appendChild(rng);
      row.appendChild(val);
      host.appendChild(row);
    });
  }

  // -------------------- Tab Switching & Click Mode Context --------------------
  function switchTab(tabKey) {
    ui.activeTab = tabKey;
    const mapping = [
      ["arm", "tab-btn-arm", "tab-pane-arm"],
      ["hand", "tab-btn-hand", "tab-pane-hand"],
      ["calib", "tab-btn-calib", "tab-pane-calib"],
    ];
    mapping.forEach(([k, btnId, paneId]) => {
      const selected = k === tabKey;
      $(btnId).setAttribute("aria-selected", selected ? "true" : "false");
      $(paneId).hidden = !selected;
    });

    const banner = $("click-mode-banner");
    const txt = $("click-mode-text");
    if (tabKey === "calib") {
      banner.classList.add("calib-mode");
      txt.textContent = "标定点击模式：在 CAM 1 与 CAM 2 点击 RM65 法兰中心点，随后点击右侧「采集当前标定样本」";
    } else {
      banner.classList.remove("calib-mode");
      txt.textContent = "抓瓶点击模式：在 CAM 1 与 CAM 2 点击水瓶中部，自动三角测距输出 3D 坐标 (X, Y, Z)";
    }
  }

  // -------------------- Dual Camera Click-to-Mark --------------------
  function bindCameraClick(viewportId, camKey) {
    const el = $(viewportId);
    el.addEventListener("click", async (ev) => {
      const rect = el.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return;
      const uNorm = Math.max(0, Math.min(1, (ev.clientX - rect.left) / rect.width));
      const vNorm = Math.max(0, Math.min(1, (ev.clientY - rect.top) / rect.height));
      const res = await apiPost("/api/vision/click", {
        cam_key: camKey,
        u_norm: uNorm,
        v_norm: vNorm,
      });
      if (res.ok) {
        if (res.triangulated && res.triangulated.ok && ui.activeTab !== "calib") {
          const p = res.triangulated.bottle_3d_m;
          showToast(
            `双目定位: (${(p[0] * 1000).toFixed(0)}, ${(p[1] * 1000).toFixed(0)}, ${(p[2] * 1000).toFixed(0)}) mm`,
            "success"
          );
        }
        pollStateOnce();
      }
    });
  }

  // -------------------- REAL Mode Confirmation Modal --------------------
  function openRealModal() {
    ui.modalOpener = document.activeElement;
    const modal = $("real-modal");
    modal.classList.remove("hidden");
    $("inp-real-confirm").value = "";
    $("inp-real-confirm").focus();
  }

  function closeRealModal() {
    $("real-modal").classList.add("hidden");
    if (ui.modalOpener && typeof ui.modalOpener.focus === "function") {
      ui.modalOpener.focus();
    }
  }

  // -------------------- State Renderers --------------------
  function renderState(s) {
    ui.lastState = s;
    const isReal = s.mode === "REAL";
    const isEstop = Boolean(s.estop);

    // Header Mode & Connection Badges
    $("btn-mode-sim").className = !isReal ? "active-sim" : "";
    $("btn-mode-sim").setAttribute("aria-pressed", !isReal ? "true" : "false");
    $("btn-mode-real").className = isReal ? "active-real" : "";
    $("btn-mode-real").setAttribute("aria-pressed", isReal ? "true" : "false");

    const rmPill = $("pill-rm65");
    rmPill.className = `pill ${isReal ? (s.readonly ? "warn" : "ok") : "info"}`;
    $("txt-rm65-badge").textContent = isReal
      ? `RM65 REAL${s.readonly ? " 只读" : ""}`
      : "RM65 SIM";

    const r2Pill = $("pill-revo2");
    r2Pill.className = `pill ${s.revo2_connected ? "ok" : "danger"}`;
    const voltStr = s.revo2_voltage_v ? ` ${s.revo2_voltage_v}V` : "";
    $("txt-revo2-badge").textContent = `Revo2 ID:${s.revo2_device_id || "--"}${voltStr}`;

    const thPill = $("pill-thumb");
    thPill.className = `pill ${s.thumb_aux_ready ? "ok" : "warn"}`;
    $("txt-thumb-badge").textContent = s.thumb_aux_ready
      ? `ch1=${s.hand_pos[1]} 就绪`
      : `ch1=${s.hand_pos[1]} 需预备`;

    // Thermal Watchdog Pill & Bar
    const tPill = $("pill-thermal");
    const tRem = Number(s.thermal_remaining_s || 25);
    const tLim = Number(s.thermal_limit_s || 25);
    const tPct = Math.max(0, Math.min(100, (tRem / tLim) * 100));
    if (s.thermal_active) {
      tPill.className = `pill ${tRem <= 8 ? "danger" : "warn"}`;
      $("txt-thermal-badge").textContent = `发力计时 ${tRem.toFixed(1)}s`;
      $("txt-thermal-panel").textContent = `发力倒计时 ${tRem.toFixed(1)} / ${tLim.toFixed(0)}s`;
      $("bar-thermal").className = `progress-fill ${tRem <= 8 ? "danger" : "warn"}`;
    } else {
      tPill.className = "pill";
      $("txt-thermal-badge").textContent = `温控 ${tLim.toFixed(0)}s 待机`;
      $("txt-thermal-panel").textContent = "25.0s 看门狗待机";
      $("bar-thermal").className = "progress-fill info";
    }
    $("bar-thermal").style.width = `${tPct.toFixed(1)}%`;

    // E-STOP Visuals
    $("btn-estop").classList.toggle("estop-latched", isEstop);
    $("btn-clear-estop").classList.toggle("hidden", !isEstop);

    // FPS & Click Coordinates
    $("fps-front").textContent = `${Number(s.fps_front || 0).toFixed(1)} FPS`;
    $("fps-side").textContent = `${Number(s.fps_side || 0).toFixed(1)} FPS`;
    const cf = s.manual_clicks && s.manual_clicks.front;
    const cs = s.manual_clicks && s.manual_clicks.side;
    const cfTxt = cf ? `(${cf.u_px}, ${cf.v_px})` : "未选";
    const csTxt = cs ? `(${cs.u_px}, ${cs.v_px})` : "未选";
    $("click-front-badge").textContent = `标点: ${cfTxt}`;
    $("click-side-badge").textContent = `标点: ${csTxt}`;
    $("click-coords-summary").textContent = `CAM1: ${cfTxt} | CAM2: ${csTxt}`;

    // Bottle 3D HUD Strip
    if (Array.isArray(s.bottle_3d_m) && s.bottle_3d_m.length >= 3) {
      const [bx, by, bz] = s.bottle_3d_m;
      $("hud-bottle-3d").textContent = `${(bx * 1000).toFixed(0)}, ${(by * 1000).toFixed(0)}, ${(bz * 1000).toFixed(0)} mm`;
      $("hud-bottle-src").textContent = `来源: ${s.bottle_3d_source || "auto"}`;
    } else {
      $("hud-bottle-3d").textContent = "-- , -- , --";
      $("hud-bottle-src").textContent = "来源: 请点击双图或定位";
    }

    if (s.bottle_ray_gap_mm !== null && s.bottle_ray_gap_mm !== undefined) {
      $("hud-ray-gap").textContent = `${Number(s.bottle_ray_gap_mm).toFixed(2)} mm`;
      $("hud-ray-gap").className = `metric-val mono ${s.bottle_ray_gap_mm <= 8 ? "ok" : "warn"}`;
    } else {
      $("hud-ray-gap").textContent = "-- mm";
      $("hud-ray-gap").className = "metric-val mono";
    }

    const cal = s.calib_status || {};
    $("hud-calib-mode").textContent = `标定: ${cal.mode_active || "--"}`;

    const liftMm = Number(s.bottle_lift_mm || 0);
    $("hud-bottle-lift").textContent = `${liftMm.toFixed(1)} mm`;
    $("hud-bottle-lift").className = `metric-val mono ${liftMm >= 40 ? "ok" : ""}`;
    $("hud-bottle-mass").textContent = `质量: ${(Number(s.bottle_mass_kg || 0.38) * 1000).toFixed(0)} g`;

    const tiltDeg = Number(s.bottle_tilt_deg || 0);
    const tiltEl = $("hud-bottle-tilt");
    if (s.bottle_knocked) {
      tiltEl.textContent = `${tiltDeg.toFixed(1)}° · 已倾倒`;
      tiltEl.className = "metric-val mono danger";
    } else if (tiltDeg > 15) {
      tiltEl.textContent = `${tiltDeg.toFixed(1)}° · 偏斜`;
      tiltEl.className = "metric-val mono warn";
    } else {
      tiltEl.textContent = `${tiltDeg.toFixed(1)}° · 直立`;
      tiltEl.className = "metric-val mono ok";
    }
    $("hud-stage-txt").textContent = `阶段: ${s.task_stage || "IDLE"}`;

    // SIM Bottle Mass Toolbar
    document.querySelectorAll(".btn-mass").forEach((btn) => {
      const m = Number(btn.dataset.mass);
      btn.classList.toggle("active", Math.abs(m - Number(s.bottle_mass_kg || 0.38)) < 0.04);
      btn.disabled = isReal;
    });
    $("btn-sim-random-bottle").disabled = isReal;

    // 6-Stage Stepper
    const activeStage = s.task_stage || "IDLE";
    const activeIdx = STAGE_LIST.indexOf(activeStage);
    document.querySelectorAll(".step-btn").forEach((btn, idx) => {
      const st = btn.dataset.stage;
      btn.classList.remove("step-active", "step-done");
      if (activeStage === "DONE") {
        btn.classList.add("step-done");
      } else if (st === activeStage) {
        btn.classList.add("step-active");
      } else if (activeIdx > idx) {
        btn.classList.add("step-done");
      }
    });

    const pBadge = $("pipeline-busy-badge");
    pBadge.textContent = isEstop ? "急停 ESTOP" : (s.motion_busy ? `执行中 ${activeStage}` : activeStage);
    pBadge.className = `pill mono ${isEstop ? "danger" : (s.motion_busy ? "warn" : (activeStage === "DONE" ? "ok" : "info"))}`;

    $("btn-run-act").disabled = isReal || !s.act_model_available;
    $("txt-act-btn").textContent = s.act_model_available ? "运行 ACT 策略 (SIM)" : "ACT 权重未就绪";

    // Tab 1: Flange Z Fence & Arm Joints
    const fxyz = s.flange_xyz_mm || [0, 0, 0];
    const frpy = s.flange_rpy_deg || [0, 0, 0];
    const zMm = Number(fxyz[2] || 0);
    const minZ = Number(s.min_flange_z_mm || 50);
    $("txt-flange-z").textContent = `Z = ${zMm.toFixed(1)} mm`;
    $("txt-flange-z").style.color = zMm < minZ + 20 ? "var(--color-destructive)" : (zMm < minZ + 60 ? "var(--color-warning)" : "var(--color-accent)");
    const zPct = Math.max(4, Math.min(100, (zMm / 450) * 100));
    $("bar-flange-z").style.width = `${zPct.toFixed(1)}%`;
    $("bar-flange-z").className = `progress-fill ${zMm < minZ + 20 ? "danger" : (zMm < minZ + 60 ? "warn" : "")}`;
    const poseLine = `XYZ: ${fxyz[0].toFixed(1)}, ${fxyz[1].toFixed(1)}, ${fxyz[2].toFixed(1)} mm | RPY: ${frpy[0].toFixed(1)}, ${frpy[1].toFixed(1)}, ${frpy[2].toFixed(1)}°`;
    $("txt-flange-pose").textContent = poseLine;
    $("overview-flange-txt").textContent = poseLine;

    // Speed Cap Slider
    if (!ui.draggingSpeed) {
      const spdSlider = $("slider-speed");
      spdSlider.max = String(s.max_speed_allowed_deg_s || 60);
      spdSlider.value = String(s.speed_cap_deg_s || 20);
      $("txt-speed-cap").textContent = `${Number(s.speed_cap_deg_s || 20).toFixed(1)} deg/s`;
      $("txt-speed-hard").textContent = `MAX ${Number(s.max_speed_allowed_deg_s || 60).toFixed(0)}`;
    }

    // Joint Sliders Sync
    if (!ui.draggingJoints && Array.isArray(s.arm_deg) && s.arm_deg.length >= 6) {
      for (let i = 0; i < 6; i++) {
        const sl = $(`slider-j${i}`);
        if (sl) {
          sl.value = String(s.arm_deg[i]);
          $(`val-j${i}`).textContent = `${Number(s.arm_deg[i]).toFixed(1)}°`;
        }
      }
    }

    // Recorder Status
    const rec = s.rec_status || {};
    $("txt-rec-badge").textContent = `已存 ${rec.saved_episodes || 0} 条 / ${rec.saved_frames || 0} 帧`;
    $("txt-rec-live").textContent = rec.recording
      ? `录制中 · ${rec.current_frames || 0} 帧 (${Number(rec.duration_s || 0).toFixed(1)}s @ 15Hz)`
      : (rec.last_saved_msg || "待机 · web_teleop_bottle (12D + 双 Astra RGB)");
    $("btn-rec-start").disabled = Boolean(rec.recording);
    $("btn-rec-save").disabled = !rec.recording;
    $("btn-rec-discard").disabled = !rec.recording;

    // Tab 2: Revo 2 Aperture, Force Presets, Live Current Meters & Position Sliders
    const padMm = Number(s.aperture_pad_mm || 0);
    const tipMm = Number(s.aperture_tip_mm || 0);
    $("txt-aperture-val").textContent = `${padMm.toFixed(1)} 指腹 / ${tipMm.toFixed(1)} 指尖 mm`;
    const apPct = Math.max(5, Math.min(100, (padMm / 110) * 100));
    $("bar-aperture").style.width = `${apPct.toFixed(1)}%`;
    $("bar-aperture").className = `progress-fill ${padMm >= 78 ? "" : "warn"}`;

    document.querySelectorAll(".preset-btn").forEach((btn) => {
      btn.classList.toggle("preset-active", btn.dataset.preset === s.active_force_preset && s.active_force_preset !== "release");
    });

    const curMa = s.hand_currents_ma || [0, 0, 0, 0, 0, 0];
    const cmdMa = s.hand_force_cmd_ma || [0, 0, 0, 0, 0, 0];
    const cFlags = s.hand_contact_flags || [false, false, false, false, false, false];
    FINGER_META.forEach((f) => {
      const mVal = Math.abs(Number(curMa[f.idx] || 0));
      const pct = Math.min(100, (mVal / f.maxMa) * 100);
      const bar = $(`meter-bar-${f.idx}`);
      if (bar) {
        bar.style.width = `${pct.toFixed(1)}%`;
        bar.className = `progress-fill ${pct > 82 ? "danger" : (pct > 55 ? "warn" : "info")}`;
      }
      const txt = $(`meter-val-${f.idx}`);
      if (txt) txt.textContent = `${mVal}/${cmdMa[f.idx]}mA`;
      const chip = $(`meter-contact-${f.idx}`);
      if (chip) {
        const hit = Boolean(cFlags[f.idx]);
        chip.textContent = hit ? "接触" : "空闲";
        chip.className = `contact-chip ${hit ? "on" : ""}`;
      }
    });

    if (!ui.draggingPos && Array.isArray(s.hand_pos) && s.hand_pos.length >= 6) {
      for (let i = 0; i < 6; i++) {
        const sl = $(`slider-pos-${i}`);
        if (sl) {
          sl.value = String(s.hand_pos[i]);
          $(`val-pos-${i}`).textContent = String(s.hand_pos[i]);
        }
      }
    }

    // Tab 3: Calibration Table & Metrics
    const samples = s.calib_samples || [];
    $("txt-calib-cnt").textContent = `${samples.length} / >=6 样本`;
    $("txt-calib-cnt").style.color = samples.length >= 6 ? "var(--color-accent)" : "var(--color-warning)";
    const tbody = $("calib-table-body");
    tbody.innerHTML = "";
    if (samples.length === 0) {
      const tr = document.createElement("tr");
      const td = document.createElement("td");
      td.colSpan = 4;
      td.style.color = "var(--color-muted-foreground)";
      td.textContent = "暂无标定采样点（点击双视图法兰中心后点「采集」）";
      tr.appendChild(td);
      tbody.appendChild(tr);
    } else {
      samples.forEach((smp) => {
        const tr = document.createElement("tr");
        const xyz = smp.flange_xyz_m || [0, 0, 0];
        const u1 = smp.uv1_px || [0, 0];
        const u2 = smp.uv2_px || [0, 0];
        [
          String(smp.index),
          `${(xyz[0] * 1000).toFixed(0)}, ${(xyz[1] * 1000).toFixed(0)}, ${(xyz[2] * 1000).toFixed(0)}`,
          `${u1[0].toFixed(0)}, ${u1[1].toFixed(0)}`,
          `${u2[0].toFixed(0)}, ${u2[1].toFixed(0)}`,
        ].forEach((cellTxt) => {
          const td = document.createElement("td");
          td.textContent = cellTxt;
          tr.appendChild(td);
        });
        tbody.appendChild(tr);
      });
    }

    $("txt-calib-rms").textContent = cal.rms_px !== null && cal.rms_px !== undefined ? `${cal.rms_px} px` : "-- px";
    $("txt-calib-3d").textContent = cal.err_3d_mm !== null && cal.err_3d_mm !== undefined ? `${cal.err_3d_mm} mm` : "-- mm";
    $("txt-calib-path").textContent = `标定文件: ${cal.calib_path || "--"} (${cal.loaded ? "已加载" : "未生成"})`;

    // Event Logs
    const logEl = $("event-log");
    const logs = s.logs || [];
    logEl.innerHTML = "";
    for (let i = logs.length - 1; i >= 0; i--) {
      const row = document.createElement("div");
      row.className = "log-row";
      const ts = document.createElement("span");
      ts.className = "log-ts";
      ts.textContent = logs[i].time;
      const msg = document.createElement("span");
      msg.className = `log-msg ${logs[i].level || "info"}`;
      msg.textContent = logs[i].msg;
      row.appendChild(ts);
      row.appendChild(msg);
      logEl.appendChild(row);
    }
  }

  async function pollStateOnce() {
    try {
      const resp = await fetch("/api/state", { cache: "no-store" });
      if (!resp.ok) return;
      const data = await resp.json();
      renderState(data);
    } catch (_err) {
      // ignore transient poll glitch
    }
  }

  // -------------------- Event Bindings --------------------
  function bindEvents() {
    // Tabs
    $("tab-btn-arm").addEventListener("click", () => switchTab("arm"));
    $("tab-btn-hand").addEventListener("click", () => switchTab("hand"));
    $("tab-btn-calib").addEventListener("click", () => switchTab("calib"));

    // Mode Switching & REAL Modal
    $("btn-mode-sim").addEventListener("click", async () => {
      const res = await apiPost("/api/mode", { mode: "SIM" });
      if (res.ok) showToast("已安全切换至 SIM 数字孪生模式", "success");
      pollStateOnce();
    });
    $("btn-mode-real").addEventListener("click", () => openRealModal());
    $("btn-real-cancel").addEventListener("click", () => closeRealModal());
    $("btn-real-confirm").addEventListener("click", async () => {
      const confirm = $("inp-real-confirm").value.trim();
      if (confirm !== "YES") {
        showToast("请在确认框中准确输入大写 YES", "warn");
        $("inp-real-confirm").focus();
        return;
      }
      const res = await apiPost("/api/mode", {
        mode: "REAL",
        confirm,
        ip: $("inp-real-ip").value.trim(),
        port: Number($("inp-real-port").value || 8080),
        readonly: $("chk-real-readonly").checked,
        cam_indices: [Number($("inp-cam1-idx").value || 1), Number($("inp-cam2-idx").value || 2)],
      });
      if (res.ok) {
        closeRealModal();
        showToast(`已连接 REAL 真机 (${res.rm65_ip})`, "warn");
      }
      pollStateOnce();
    });

    // Global E-STOP & Clear
    $("btn-estop").addEventListener("click", async () => {
      await apiPost("/api/estop");
      showToast("全局 E-STOP 已触发，机械臂停止且 Revo 2 电流归零", "error");
      pollStateOnce();
    });
    $("btn-clear-estop").addEventListener("click", async () => {
      const res = await apiPost("/api/estop/clear");
      if (res.ok) showToast("已解除急停锁定", "success");
      pollStateOnce();
    });

    // Camera Clicks, Locate, Overview Toggle
    bindCameraClick("viewport-front", "front");
    bindCameraClick("viewport-side", "side");

    $("btn-locate-now").addEventListener("click", async () => {
      const res = await apiPost("/api/vision/locate");
      if (res.ok && res.bottle_3d_m) {
        const p = res.bottle_3d_m;
        showToast(`定位成功: X=${(p[0] * 1000).toFixed(0)} Y=${(p[1] * 1000).toFixed(0)} Z=${(p[2] * 1000).toFixed(0)} mm`, "success");
      }
      pollStateOnce();
    });
    $("btn-clear-clicks").addEventListener("click", async () => {
      await apiPost("/api/vision/click", { clear: true });
      pollStateOnce();
    });
    $("btn-toggle-overview").addEventListener("click", () => {
      ui.overviewOpen = !ui.overviewOpen;
      const drawer = $("overview-drawer");
      const img = $("stream-overview");
      drawer.classList.toggle("hidden", !ui.overviewOpen);
      $("btn-toggle-overview").setAttribute("aria-expanded", ui.overviewOpen ? "true" : "false");
      img.src = ui.overviewOpen ? `/stream/overview?t=${Date.now()}` : "";
    });

    // SIM Bottle Mass & Randomize
    document.querySelectorAll(".btn-mass").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const mass = Number(btn.dataset.mass);
        const curXY = ui.lastState && ui.lastState.bottle_true_xy_m ? ui.lastState.bottle_true_xy_m : null;
        const res = await apiPost("/api/sim/reset_bottle", { bottle_xy: curXY, bottle_mass_kg: mass });
        if (res.ok) showToast(`水瓶质量已切换为 ${(mass * 1000).toFixed(0)} g`, "info");
        pollStateOnce();
      });
    });
    $("btn-sim-random-bottle").addEventListener("click", async () => {
      const mass = (ui.lastState && ui.lastState.bottle_mass_kg) || 0.38;
      const res = await apiPost("/api/sim/reset_bottle", { bottle_xy: null, bottle_mass_kg: mass });
      if (res.ok) showToast("已随机摆放新水瓶位置", "info");
      pollStateOnce();
    });

    // 6-Stage Stepper & Automation
    document.querySelectorAll(".step-btn").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const stage = btn.dataset.stage;
        const preset = $("sel-auto-preset").value;
        const res = await apiPost("/api/grasp/stage", { stage, force_preset: preset });
        if (res.ok) showToast(`已启动阶段 ${stage}`, "info");
        pollStateOnce();
      });
    });
    $("btn-run-full-grasp").addEventListener("click", async () => {
      const preset = $("sel-auto-preset").value;
      const res = await apiPost("/api/grasp/full", { force_preset: preset });
      if (res.ok) showToast(`启动 6 阶段一键抓瓶 (${preset})`, "success");
      pollStateOnce();
    });
    $("btn-cancel-motion").addEventListener("click", async () => {
      await apiPost("/api/grasp/cancel");
      showToast("已发送停止动作指令", "warn");
      pollStateOnce();
    });
    $("btn-run-act").addEventListener("click", async () => {
      const res = await apiPost("/api/grasp/act_rollout", { max_steps: 120 });
      if (res.ok) showToast("已启动 ACT 策略仿真闭环推理", "success");
      pollStateOnce();
    });

    // Tab 1: Speed, Start Pose, Jog, Joints, Recorder
    const spdSlider = $("slider-speed");
    spdSlider.addEventListener("pointerdown", () => { ui.draggingSpeed = true; });
    spdSlider.addEventListener("input", () => {
      $("txt-speed-cap").textContent = `${Number(spdSlider.value).toFixed(1)} deg/s`;
    });
    spdSlider.addEventListener("change", async () => {
      ui.draggingSpeed = false;
      await apiPost("/api/arm/speed", { speed_deg_s: Number(spdSlider.value) });
    });

    $("btn-start-pose").addEventListener("click", async () => {
      const res = await apiPost("/api/arm/start_pose");
      if (res.ok) showToast("已回到 -X 侧向抓瓶预备位 (ch1=900)", "success");
      pollStateOnce();
    });

    document.querySelectorAll(".btn-step").forEach((btn) => {
      btn.addEventListener("click", () => {
        ui.jogStepMm = Number(btn.dataset.step);
        document.querySelectorAll(".btn-step").forEach((b) => {
          b.classList.toggle("btn-primary", b === btn);
          b.classList.toggle("active", b === btn);
        });
      });
    });

    const sendJog = async (code) => {
      const d = ui.jogStepMm;
      const dy = ui.jogYawDeg;
      const map = {
        "x+": { dx_mm: d }, "x-": { dx_mm: -d },
        "y+": { dy_mm: d }, "y-": { dy_mm: -d },
        "z+": { dz_mm: d }, "z-": { dz_mm: -d },
        "yaw+": { dyaw_deg: dy }, "yaw-": { dyaw_deg: -dy },
      };
      if (!map[code]) return;
      await apiPost("/api/arm/jog", map[code]);
      pollStateOnce();
    };
    document.querySelectorAll(".jog-btn").forEach((btn) => {
      btn.addEventListener("click", () => sendJog(btn.dataset.jog));
    });

    $("btn-apply-joints").addEventListener("click", async () => {
      const q = [];
      for (let i = 0; i < 6; i++) q.push(Number($(`slider-j${i}`).value));
      const res = await apiPost("/api/arm/joints", { joints_6: q });
      if (res.ok) showToast("已下发 6 轴关节目标", "success");
      pollStateOnce();
    });

    $("btn-rec-start").addEventListener("click", async () => {
      const res = await apiPost("/api/record/start");
      if (res.ok) showToast("开始 15 Hz LeRobot 12D 演示录制", "info");
      pollStateOnce();
    });
    $("btn-rec-save").addEventListener("click", async () => {
      const res = await apiPost("/api/record/stop", { save: true });
      if (res.ok) showToast("演示已保存至 LeRobot 数据集", "success");
      pollStateOnce();
    });
    $("btn-rec-discard").addEventListener("click", async () => {
      await apiPost("/api/record/stop", { save: false });
      showToast("已丢弃本次录制缓存", "warn");
      pollStateOnce();
    });

    // Tab 2: Revo 2 Thumb Max, Force Presets, Custom Force, Release, Positions
    $("btn-thumb-max").addEventListener("click", async () => {
      const res = await apiPost("/api/hand/thumb_max");
      if (res.ok) showToast("大拇指大关节最大位 ch1=900 就绪", "success");
      pollStateOnce();
    });

    document.querySelectorAll(".preset-btn").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const preset = btn.dataset.preset;
        const res = await apiPost("/api/hand/force_preset", { preset });
        if (res.ok) {
          if (res.hand_force_cmd_ma) {
            res.hand_force_cmd_ma.forEach((v, idx) => {
              const sl = $(`slider-frc-${idx}`);
              if (sl) {
                sl.value = String(v);
                $(`val-frc-${idx}`).textContent = `${v}mA`;
              }
            });
          }
          showToast(`已应用发力预设: ${preset}`, preset === "release" ? "info" : "success");
        }
        pollStateOnce();
      });
    });

    $("btn-apply-force").addEventListener("click", async () => {
      const vals = [];
      for (let i = 0; i < 6; i++) vals.push(Number($(`slider-frc-${i}`).value));
      const res = await apiPost("/api/hand/force", { currents_ma_6: vals });
      if (res.ok) showToast(`已下发自定义发力电流: [${vals.join(", ")}] mA`, "warn");
      pollStateOnce();
    });

    $("btn-release-force").addEventListener("click", async () => {
      const res = await apiPost("/api/hand/release");
      if (res.ok) showToast("Revo 2 全部 6 通道电流已归零卸力", "success");
      pollStateOnce();
    });

    $("btn-apply-hand-pos").addEventListener("click", async () => {
      const vals = [];
      for (let i = 0; i < 6; i++) vals.push(Number($(`slider-pos-${i}`).value));
      const res = await apiPost("/api/hand/positions", { positions_6: vals, time_ms: 600 });
      if (res.ok) showToast("已同步下发 Revo 2 六通道位置 (1052..1054)", "success");
      pollStateOnce();
    });

    // Tab 3: Dual Camera Scan, Config & Calibration
    $("btn-scan-cams").addEventListener("click", async () => {
      const res = await apiPost("/api/vision/scan");
      if (res.ok) {
        const list = res.cameras || [];
        $("scanned-cams-box").textContent = list.length
          ? list.map((c) => `#${c.index} (${c.width || "?"}x${c.height || "?"})`).join(" | ")
          : "未检测到可用 USB 摄像头";
        showToast(`扫描发现 ${list.length} 路可用摄像头`, "info");
      }
    });

    $("slider-exp").addEventListener("input", () => {
      $("txt-exp-val").textContent = $("slider-exp").value;
    });

    $("btn-apply-cam-cfg").addEventListener("click", async () => {
      const res = await apiPost("/api/vision/config", {
        indices: [Number($("inp-cam1-idx").value || 1), Number($("inp-cam2-idx").value || 2)],
        source: $("sel-cam-source").value,
        exposure_lock: $("chk-exp-lock").checked,
        exposure_val: Number($("slider-exp").value || -6),
      });
      if (res.ok) showToast(`双相机配置已生效 (${res.camera_source})`, "success");
      pollStateOnce();
    });

    $("btn-calib-add").addEventListener("click", async () => {
      const res = await apiPost("/api/calib/add", {});
      if (res.ok) showToast(`已采集第 ${res.count} 组手眼标定样本`, "success");
      pollStateOnce();
    });
    $("btn-calib-clear").addEventListener("click", async () => {
      await apiPost("/api/calib/clear");
      showToast("已清空标定样本", "warn");
      pollStateOnce();
    });
    $("btn-calib-solve").addEventListener("click", async () => {
      const res = await apiPost("/api/calib/solve");
      if (res.ok) showToast(`标定解算保存成功! RMS=${res.rms_px}px, 3D=${res.err_3d_mm}mm`, "success");
      pollStateOnce();
    });

    // Global Keyboard Shortcuts: Space = E-STOP, Escape = Close Modal, Optional W/S/A/D/R/F/Q/E Jog
    window.addEventListener("keydown", (ev) => {
      const tag = (ev.target && ev.target.tagName || "").toUpperCase();
      const inInput = tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT";

      if (ev.key === "Escape" && !$("real-modal").classList.contains("hidden")) {
        closeRealModal();
        return;
      }

      if (ev.code === "Space" && !inInput) {
        ev.preventDefault();
        apiPost("/api/estop").then(() => {
          showToast("快捷键 Space 触发全局 E-STOP！", "error");
          pollStateOnce();
        });
        return;
      }

      if (!inInput && $("chk-kbd-teleop").checked) {
        const keyMap = {
          KeyW: "x+", KeyS: "x-",
          KeyA: "y+", KeyD: "y-",
          KeyR: "z+", KeyF: "z-",
          KeyQ: "yaw+", KeyE: "yaw-",
        };
        if (keyMap[ev.code]) {
          ev.preventDefault();
          sendJog(keyMap[ev.code]);
        }
      }
    });
  }

  // -------------------- Init --------------------
  function init() {
    buildJointSliders();
    buildForceSliders();
    buildCurrentMeters();
    buildPositionSliders();
    bindEvents();
    pollStateOnce();
    ui.pollTimer = window.setInterval(pollStateOnce, 280);
  }

  document.addEventListener("DOMContentLoaded", init);
})();
