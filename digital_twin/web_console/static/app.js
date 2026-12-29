/* RM65-B Cap Console — Frontend Controller (Zero-dependency ES6) */

(function () {
  "use strict";

  const JOINT_LIMITS_DEFAULT = [
    [-175, 175],
    [-127, 127],
    [-132, 132],
    [-175, 175],
    [-125, 125],
    [-170, 170],
  ];

  const STAGE_ORDER = [
    "APPROACHING",
    "CLOSING",
    "CONTACT_HOLD_1S",
    "TWISTING",
    "LIFTING",
    "REWINDING",
  ];

  const state = {
    stepMm: 5,
    yawStepDeg: 8,
    crosshairOn: true,
    latest: null,
    draggingJointIdx: -1,
    jointSendTimer: null,
    jogInFlight: false,
    modalOpen: false,
    lastOpener: null,
  };

  // ==================== Helpers ====================
  const $ = (id) => document.getElementById(id);

  function showToast(message, type = "info", durationMs = 3400) {
    const container = $("toast-container");
    const el = document.createElement("div");
    el.className = `toast ${type}`;
    el.textContent = message;
    container.appendChild(el);
    setTimeout(() => {
      el.remove();
    }, durationMs);
  }

  async function apiPost(url, payload = {}) {
    try {
      const resp = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok || data.ok === false) {
        const err = data.error || `请求失败 (${resp.status})`;
        showToast(err, "error", 4200);
        return { ok: false, error: err, data };
      }
      return { ok: true, data };
    } catch (e) {
      const err = `网络或服务连接中断: ${e.message}`;
      showToast(err, "error", 4200);
      return { ok: false, error: err };
    }
  }

  async function apiGet(url) {
    const resp = await fetch(url, { cache: "no-store" });
    return resp.json();
  }

  // ==================== Build 6-Axis Joint Sliders ====================
  function buildJointSliders() {
    const container = $("joints-container");
    container.innerHTML = "";
    for (let i = 0; i < 6; i++) {
      const [lo, hi] = JOINT_LIMITS_DEFAULT[i];
      const row = document.createElement("div");
      row.className = "joint-row";
      row.innerHTML = `
        <label class="joint-label" for="joint-slider-${i}">J${i + 1}</label>
        <div class="joint-slider-wrap">
          <input id="joint-slider-${i}" type="range" min="${lo}" max="${hi}" step="0.5" value="0" aria-label="关节 J${i + 1} 目标角度" />
          <div class="joint-limits-hint"><span>${lo}°</span><span>${hi}°</span></div>
        </div>
        <span id="joint-val-${i}" class="joint-val mono">0.0°</span>
      `;
      container.appendChild(row);

      const slider = row.querySelector(`#joint-slider-${i}`);
      const valSpan = row.querySelector(`#joint-val-${i}`);

      slider.addEventListener("pointerdown", () => {
        state.draggingJointIdx = i;
      });
      slider.addEventListener("pointerup", () => {
        state.draggingJointIdx = -1;
        sendJointSlidersNow();
      });
      slider.addEventListener("input", () => {
        valSpan.textContent = `${Number(slider.value).toFixed(1)}°`;
        clearTimeout(state.jointSendTimer);
        state.jointSendTimer = setTimeout(sendJointSlidersNow, 90);
      });
      slider.addEventListener("change", () => {
        state.draggingJointIdx = -1;
        sendJointSlidersNow();
      });
    }
  }

  function sendJointSlidersNow() {
    const joints = [];
    for (let i = 0; i < 6; i++) {
      joints.push(Number($(`joint-slider-${i}`).value));
    }
    apiPost("/api/joints", { joints_deg: joints });
  }

  // ==================== Render Telemetry ====================
  function renderState(s) {
    state.latest = s;

    // Mode buttons
    const isReal = s.mode === "REAL";
    $("btn-mode-sim").classList.toggle("active-sim", !isReal);
    $("btn-mode-sim").setAttribute("aria-pressed", String(!isReal));
    $("btn-mode-real").classList.toggle("active-real", isReal);
    $("btn-mode-real").setAttribute("aria-pressed", String(isReal));

    // Camera source buttons
    const camReal = s.camera_source === "REAL";
    $("btn-cam-sim").classList.toggle("active-sim", !camReal);
    $("btn-cam-sim").setAttribute("aria-pressed", String(!camReal));
    $("btn-cam-real").classList.toggle("active-real", camReal);
    $("btn-cam-real").setAttribute("aria-pressed", String(camReal));

    // Exposure sync
    $("chk-exposure-lock").checked = Boolean(s.exposure_lock);
    if (document.activeElement !== $("slider-exposure")) {
      $("slider-exposure").value = String(s.exposure_val ?? -6);
    }
    $("val-exposure").textContent = String(s.exposure_val ?? -6);

    // Stage badge
    const stage = s.stage || "IDLE";
    $("stage-pill").setAttribute("data-stage", stage);
    $("stage-text").textContent = stage;

    // FPS
    $("fps-front").textContent = `${Number(s.fps_front || 0).toFixed(1)} FPS`;
    $("fps-side").textContent = `${Number(s.fps_side || 0).toFixed(1)} FPS`;

    // Telemetry HUD (REAL 模式下不显示 SIM 假真值)
    const hasSimTruth = s.xy_err_mm !== null && s.xy_err_mm !== undefined;
    const xyEl = $("hud-xy-err");
    if (hasSimTruth) {
      const xyErr = Number(s.xy_err_mm);
      const zErr = Number(s.z_err_mm ?? 0);
      xyEl.textContent = `${xyErr.toFixed(1)} mm`;
      xyEl.className = `metric-value mono ${xyErr <= 35 ? "ok" : xyErr <= 80 ? "warn" : ""}`;
      $("hud-z-err").textContent = `Z 相对瓶盖: ${zErr >= 0 ? "+" : ""}${zErr.toFixed(1)} mm`;
    } else {
      xyEl.textContent = "N/A (REAL)";
      xyEl.className = "metric-value mono";
      $("hud-z-err").textContent = "Z 相对瓶盖: 真机无上帝真值（看双相机）";
    }

    if (s.cap_spin_deg !== null && s.cap_spin_deg !== undefined) {
      const spinDeg = Number(s.cap_spin_deg);
      $("hud-cap-spin").textContent = `${spinDeg.toFixed(1)}°`;
      const spinPct = Math.max(0, Math.min(100, (spinDeg / 360.0) * 100.0));
      $("bar-cap-spin").style.width = `${spinPct.toFixed(1)}%`;
    } else {
      $("hud-cap-spin").textContent = "N/A";
      $("bar-cap-spin").style.width = "0%";
    }

    if (s.cap_lift_mm !== null && s.cap_lift_mm !== undefined) {
      $("hud-cap-lift").textContent = `${Number(s.cap_lift_mm).toFixed(2)} mm`;
    } else {
      $("hud-cap-lift").textContent = "N/A";
    }
    $("hud-round-info").textContent = `棘轮轮次: ${s.unscrew_round || 0} / ${s.unscrew_total_rounds || 3}`;

    if (Array.isArray(s.bottle_xy) && s.bottle_xy.length >= 2) {
      const bx = Math.round(s.bottle_xy[0] * 1000);
      const by = Math.round(s.bottle_xy[1] * 1000);
      $("hud-bottle-xy").textContent = `${bx}, ${by >= 0 ? "+" : ""}${by} mm`;
    } else {
      $("hud-bottle-xy").textContent = "真机视觉定位";
    }
    $("hud-speed-cap").textContent = `速度上限: ${Number(s.max_speed_deg_s || 0).toFixed(1)}°/s`;

    // Speed slider sync
    if (document.activeElement !== $("slider-speed")) {
      const pct = Math.round((s.speed_scale || 0.5) * 100);
      $("slider-speed").value = String(pct);
      $("val-speed").textContent = `${pct}%`;
    }

    // Grasp Readiness Banner (Hero Unscrew UX)
    const readyBar = $("grasp-readiness");
    const readyLabel = $("readiness-label");
    const readyDist = $("readiness-dist");
    if (!hasSimTruth) {
      readyBar.className = "grasp-readiness-bar approach";
      readyLabel.textContent = "REAL 真机模式：请通过两路 Astra Pro 画面目视对准（法兰安全下限 Z ≥ 50 mm）";
      readyDist.textContent = "实时 10 Hz 关节同步中";
    } else {
      const xyErr = Number(s.xy_err_mm);
      const zErr = Number(s.z_err_mm ?? 0);
      readyDist.textContent = `XY: ${xyErr.toFixed(1)} mm | Z: ${zErr >= 0 ? "+" : ""}${zErr.toFixed(1)} mm`;
      if (s.grasp_ready) {
        readyBar.className = "grasp-readiness-bar ready";
        readyLabel.textContent = "已进入可抓范围 (XY ≤ 35 mm) · 点击下方主按钮全自动接管抓盖与拧开";
      } else {
        readyBar.className = "grasp-readiness-bar approach";
        readyLabel.textContent = "请遥操靠近瓶盖 (XY ≤ 35 mm 就绪，或直接点击一键按钮自动补位接管)";
      }
    }

    // Stage stepper
    const activeIdx = STAGE_ORDER.indexOf(stage);
    document.querySelectorAll(".stage-step").forEach((el) => {
      const stepName = el.getAttribute("data-step");
      const idx = STAGE_ORDER.indexOf(stepName);
      el.classList.remove("active", "done");
      if (stage === "DONE") {
        el.classList.add("done");
      } else if (activeIdx >= 0) {
        if (idx < activeIdx) el.classList.add("done");
        else if (idx === activeIdx) el.classList.add("active");
      }
    });

    // Latched fingers
    const latchedSet = new Set(s.latched_fingers || []);
    document.querySelectorAll("#finger-chips .finger-chip").forEach((chip) => {
      const fn = chip.getAttribute("data-finger");
      chip.classList.toggle("latched", latchedSet.has(fn));
    });

    // Revo 2 Hand Hook info & Live Thumb/Middle Current Monitor
    if (s.hand) {
      $("hand-backend-label").textContent = s.hand.label || "";
      $("hand-hook-note").textContent = s.hand.hook_note || "";
      const curTitle = $("revo2-cur-title");
      const curDetail = $("revo2-cur-detail");
      if (curTitle && curDetail) {
        if (s.hand.real_connected && Array.isArray(s.hand.currents_ma) && s.hand.currents_ma.length >= 6) {
          const pos = s.hand.positions || [0, 0, 0, 0, 0, 0];
          const cur = s.hand.currents_ma;
          const dlt = s.hand.currents_delta_ma || [0, 0, 0, 0, 0, 0];
          const hit = Boolean(s.hand.thumb_contact);
          curTitle.textContent = hit
            ? `大拇指接触瓶盖触发! (|ΔI|=${s.hand.thumb_delta_max_ma}mA ≥ 80mA)`
            : `实时电流监测 (拇指|ΔI|=${s.hand.thumb_delta_max_ma || 0} / 食指|ΔI|=${s.hand.index_delta_ma || 0} / 中指|ΔI|=${s.hand.middle_delta_ma || 0}mA)`;
          curTitle.style.color = hit ? "#4ADE80" : "#7DD3FC";
          curDetail.textContent =
            `ch0:${pos[0]}(${cur[0]}mA) | ch1:${pos[1]}(${cur[1]}mA) | ` +
            `ch2食指:${pos[2]}(${cur[2]}mA) | ch3中指:${pos[3]}(${cur[3]}mA)`;
          if ($("slider-thumb-flex") && document.activeElement !== $("slider-thumb-flex")) {
            $("slider-thumb-flex").value = String(Math.max(55, Math.min(980, pos[0])));
            $("val-thumb-flex").textContent = String(pos[0]);
          }
          if ($("slider-thumb-aux") && document.activeElement !== $("slider-thumb-aux")) {
            $("slider-thumb-aux").value = String(Math.max(55, Math.min(980, pos[1])));
            $("val-thumb-aux").textContent = String(pos[1]);
          }
          if ($("slider-index-flex") && document.activeElement !== $("slider-index-flex")) {
            $("slider-index-flex").value = String(Math.max(55, Math.min(980, pos[2])));
            $("val-index-flex").textContent = String(pos[2]);
          }
          if ($("slider-mid-flex") && document.activeElement !== $("slider-mid-flex")) {
            $("slider-mid-flex").value = String(Math.max(55, Math.min(980, pos[3])));
            $("val-mid-flex").textContent = String(pos[3]);
          }
        } else {
          curTitle.textContent = "拇指 & 中指电流实时监测 (切至 REAL 真机模式后刷新)";
          curTitle.style.color = "";
          curDetail.textContent = "ThumbFlex(ch0): -- | ThumbAux(ch1): -- | Middle(ch3): --";
        }
      }
    }

    // Joint sliders & EE pose
    if (Array.isArray(s.joints_deg) && s.joints_deg.length >= 6) {
      for (let i = 0; i < 6; i++) {
        const val = Number(s.joints_deg[i]);
        if (state.draggingJointIdx !== i && document.activeElement !== $(`joint-slider-${i}`)) {
          $(`joint-slider-${i}`).value = String(val);
          $(`joint-val-${i}`).textContent = `${val.toFixed(1)}°`;
        }
      }
    }
    if (Array.isArray(s.ee_pose_world_mm_deg) && s.ee_pose_world_mm_deg.length >= 3) {
      const p = s.ee_pose_world_mm_deg;
      $("ee-pose-text").textContent = `EE: ${p[0].toFixed(0)}, ${p[1].toFixed(0)}, ${p[2].toFixed(0)} mm`;
    }

    // Disable random bottle / auto align in REAL mode
    $("btn-rand-bottle").disabled = isReal;
    $("btn-auto-align").disabled = isReal;

    // Recording panel telemetry (with Idle Frame Filter metrics!)
    const rec = s.record || {};
    const isRec = Boolean(rec.recording);
    $("rec-badge").textContent = isRec ? "录制中 · 15 Hz 纯 6D" : "待机 · 15 Hz 纯 6D";
    $("rec-badge").style.borderColor = isRec ? "var(--color-destructive)" : "";
    $("rec-badge").style.color = isRec ? "#FCA5A5" : "";

    $("rec-saved-eps").textContent = `${rec.saved_episodes || 0} 条`;
    $("rec-saved-frames").textContent = `累计 ${rec.saved_frames || 0} 帧 (LeRobot)`;

    const effFrames = rec.effective_frames ?? rec.current_frames ?? 0;
    const effDur = Number(rec.effective_duration_s ?? 0).toFixed(1);
    const elapsedDur = Number(rec.elapsed_duration_s ?? rec.duration_s ?? 0).toFixed(1);
    const skippedIdle = rec.skipped_idle_frames ?? 0;

    $("rec-eff-frames").textContent = `${effFrames} 帧 (${effDur}s)`;
    const effPct = Math.max(0, Math.min(100, (effFrames / 225.0) * 100.0));
    $("bar-rec-eff").style.width = `${effPct.toFixed(1)}%`;
    $("rec-elapsed").textContent = `${elapsedDur}s`;
    $("rec-skipped").textContent = `已过滤发呆静止: ${skippedIdle} 帧`;

    if (document.activeElement !== $("chk-idle-filter") && typeof rec.idle_filter_enabled === "boolean") {
      $("chk-idle-filter").checked = rec.idle_filter_enabled;
    }

    $("btn-rec-start").disabled = isRec;
    $("btn-rec-save").disabled = !isRec;
    $("btn-rec-discard").disabled = !isRec;

    // Event log
    if (Array.isArray(s.event_log)) {
      const logEl = $("event-log");
      const html = s.event_log
        .slice()
        .reverse()
        .map(
          (ev) =>
            `<div class="event-item ${ev.level || "info"}"><span class="ev-time">[${ev.time}]</span><span class="ev-msg">${escapeHtml(
              ev.msg
            )}</span></div>`
        )
        .join("");
      if (logEl.dataset.lastHtml !== html) {
        logEl.innerHTML = html;
        logEl.dataset.lastHtml = html;
      }
    }
  }

  function escapeHtml(str) {
    return String(str)
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;");
  }

  // ==================== Cartesian Jog ====================
  async function performJog(axisSpec) {
    if (state.jogInFlight) return;
    state.jogInFlight = true;
    try {
      const [axis, signStr] = axisSpec.split(":");
      const sign = Number(signStr);
      const payload = { dx_mm: 0, dy_mm: 0, dz_mm: 0, dyaw_deg: 0 };
      if (axis === "dx") payload.dx_mm = sign * state.stepMm;
      else if (axis === "dy") payload.dy_mm = sign * state.stepMm;
      else if (axis === "dz") payload.dz_mm = sign * state.stepMm;
      else if (axis === "dyaw") payload.dyaw_deg = sign * state.yawStepDeg;
      await apiPost("/api/jog", payload);
    } finally {
      state.jogInFlight = false;
    }
  }

  // ==================== REAL Mode Confirmation Modal ====================
  function openRealModal(opener) {
    state.modalOpen = true;
    state.lastOpener = opener || document.activeElement;
    $("real-modal-error").textContent = "";
    $("input-real-confirm").value = "";
    if (state.latest) {
      $("input-rm65-ip").value = state.latest.rm65_ip || "192.168.31.18";
      if (Array.isArray(state.latest.cam_indices) && state.latest.cam_indices.length >= 2) {
        $("input-cam-front").value = String(state.latest.cam_indices[0]);
        $("input-cam-side").value = String(state.latest.cam_indices[1]);
      }
    }
    $("real-modal").classList.remove("hidden");
    $("input-real-confirm").focus();
  }

  function closeRealModal() {
    state.modalOpen = false;
    $("real-modal").classList.add("hidden");
    if (state.lastOpener && typeof state.lastOpener.focus === "function") {
      state.lastOpener.focus();
    }
  }

  async function submitRealMode() {
    const confirmText = $("input-real-confirm").value.trim();
    const ip = $("input-rm65-ip").value.trim() || "192.168.31.18";
    const c0 = Number($("input-cam-front").value);
    const c1 = Number($("input-cam-side").value);

    if (confirmText !== "YES") {
      $("real-modal-error").textContent = "请准确输入大写 YES 才能确认切换真机！";
      $("input-real-confirm").focus();
      return;
    }

    $("btn-modal-confirm").disabled = true;
    $("real-modal-error").textContent = "正在尝试安全连接 RM65 真机...";
    try {
      const res = await apiPost("/api/mode", {
        mode: "REAL",
        confirm: confirmText,
        rm65_ip: ip,
        cam_indices: [c0, c1],
      });
      if (res.ok) {
        showToast(`已切换至 REAL 真机模式 (${ip})，限速 20°/s`, "warn", 4500);
        closeRealModal();
      } else {
        $("real-modal-error").textContent = res.error || "连接失败，已保持 SIM 模式";
      }
    } finally {
      $("btn-modal-confirm").disabled = false;
    }
  }

  // ==================== Event Bindings ====================
  function bindEvents() {
    // Global E-STOP
    $("btn-estop").addEventListener("click", async () => {
      const res = await apiPost("/api/estop");
      if (res.ok) showToast("E-STOP 全局急停已触发！所有运动已冻结", "error", 4500);
    });

    // Mode switching
    $("btn-mode-sim").addEventListener("click", async () => {
      if (state.latest && state.latest.mode === "SIM") return;
      const res = await apiPost("/api/mode", { mode: "SIM" });
      if (res.ok) showToast("已安全切换回 SIM 数字孪生模式", "success");
    });
    $("btn-mode-real").addEventListener("click", (ev) => {
      if (state.latest && state.latest.mode === "REAL") return;
      openRealModal(ev.currentTarget);
    });

    $("btn-modal-close").addEventListener("click", closeRealModal);
    $("btn-modal-cancel").addEventListener("click", closeRealModal);
    $("btn-modal-confirm").addEventListener("click", submitRealMode);

    // Crosshair toggle
    $("btn-crosshair").addEventListener("click", () => {
      state.crosshairOn = !state.crosshairOn;
      $("btn-crosshair").setAttribute("aria-pressed", String(state.crosshairOn));
      document.querySelectorAll(".crosshair-overlay").forEach((svg) => {
        svg.classList.toggle("hidden", !state.crosshairOn);
      });
    });

    // Camera source & exposure
    $("btn-cam-sim").addEventListener("click", async () => {
      const res = await apiPost("/api/camera", { source: "SIM" });
      if (res.ok) showToast("相机源已切换为 SIM 虚拟双 Astra Pro", "info");
    });
    $("btn-cam-real").addEventListener("click", async () => {
      const res = await apiPost("/api/camera", { source: "REAL", cam_indices: [1, 2] });
      if (res.ok) showToast("已切换至硬件双 Astra Pro (index 1, 2)", "success");
    });
    $("chk-exposure-lock").addEventListener("change", () => {
      apiPost("/api/camera", {
        exposure_lock: $("chk-exposure-lock").checked,
        exposure_val: Number($("slider-exposure").value),
      });
    });
    $("slider-exposure").addEventListener("input", () => {
      $("val-exposure").textContent = $("slider-exposure").value;
    });
    $("slider-exposure").addEventListener("change", () => {
      apiPost("/api/camera", {
        exposure_lock: $("chk-exposure-lock").checked,
        exposure_val: Number($("slider-exposure").value),
      });
    });

    // Step size buttons
    document.querySelectorAll(".step-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.stepMm = Number(btn.getAttribute("data-step"));
        document.querySelectorAll(".step-btn").forEach((b) => {
          const active = b === btn;
          b.classList.toggle("active-sim", active);
          b.setAttribute("aria-pressed", String(active));
        });
      });
    });

    // Speed slider
    $("slider-speed").addEventListener("input", () => {
      $("val-speed").textContent = `${$("slider-speed").value}%`;
    });
    $("slider-speed").addEventListener("change", () => {
      apiPost("/api/speed", { speed_scale: Number($("slider-speed").value) / 100.0 });
    });

    // Cartesian Jog buttons
    document.querySelectorAll(".btn-jog").forEach((btn) => {
      btn.addEventListener("click", () => {
        performJog(btn.getAttribute("data-jog"));
      });
    });

    // Quick Actions
    $("btn-reset").addEventListener("click", async () => {
      // [TEMP_KEEP_J1_SYNC] 临时读取是否保留当前 J1 仅同步 J2~J6
      const keepJ1 = $("chk-keep-j1") ? $("chk-keep-j1").checked : false;
      const res = await apiPost("/api/reset", { keep_bottle: true, keep_j1: keepJ1 });
      if (res.ok) {
        if (keepJ1 && Array.isArray(res.joints_deg)) {
          showToast(`已保留 J1=${res.joints_deg[0].toFixed(1)}° 不动，仅将 J2~J6 同步至数字孪生初始位`, "success", 3500);
        } else {
          showToast("已复位至安全起步位并解除急停", "success");
        }
      }
    });
    $("btn-rand-bottle").addEventListener("click", async () => {
      const res = await apiPost("/api/randomize_bottle");
      if (res.ok) showToast("已重新随机摆放水瓶位置", "info");
    });
    $("btn-auto-align").addEventListener("click", async () => {
      const res = await apiPost("/api/auto_align", { sleep_s: 0.032 });
      if (res.ok) showToast("正在自动对准瓶盖上方...", "info");
    });

    // Hero Unscrew & Single-step Hand actions
    $("btn-unscrew-auto").addEventListener("click", async () => {
      const res = await apiPost("/api/unscrew", {
        rounds: 3,
        contact_pause_s: 1.0,
        sleep_s: 0.045,
        auto_align_first: true,
      });
      if (res.ok) showToast("已接管执行 3 轮全自动抓盖与棘轮拧开！", "success", 4000);
    });
    $("btn-unscrew-cancel").addEventListener("click", async () => {
      await apiPost("/api/unscrew/cancel");
      showToast("已发送停止当前动作指令", "warn");
    });

    $("btn-hand-thumb-prep").addEventListener("click", () => apiPost("/api/hand", { action: "thumb_max_prep" }));
    $("btn-hand-mid-latch").addEventListener("click", () => apiPost("/api/hand", { action: "middle_latch" }));
    if ($("slider-clamp-power")) {
      $("slider-clamp-power").addEventListener("input", () => {
        $("val-clamp-power").textContent = `力度 ${$("slider-clamp-power").value}`;
      });
    }
    if ($("btn-full-clamp")) {
      $("btn-full-clamp").addEventListener("click", async () => {
        const power = $("slider-clamp-power") ? Number($("slider-clamp-power").value) : 800;
        const res = await apiPost("/api/hand", { action: "index_middle_full_clamp", power });
        if (res.ok) showToast(`已启动食指+中指全力夹紧 (电流力度=${power})`, "warn", 3500);
      });
    }
    if ($("btn-full-release")) {
      $("btn-full-release").addEventListener("click", async () => {
        const res = await apiPost("/api/hand", { action: "index_middle_release" });
        if (res.ok) showToast("已立即卸力并松开食指与中指（大拇指不动）", "info", 2800);
      });
    }
    // [TEMP_THUMB_MID_RING_CLAMP] 临时板块：大拇指 + 中指 + 无名指发力夹紧与卸力松开
    if ($("slider-all5-power")) {
      $("slider-all5-power").addEventListener("input", () => {
        $("val-all5-power").textContent = `力度 ${$("slider-all5-power").value}`;
      });
    }
    if ($("btn-all5-clamp")) {
      $("btn-all5-clamp").addEventListener("click", async () => {
        const power = $("slider-all5-power") ? Number($("slider-all5-power").value) : 800;
        const res = await apiPost("/api/hand", { action: "thumb_mid_ring_clamp", power });
        if (res.ok) showToast(`[临时] 已启动大拇指+中指+无名指全力夹紧 (力度=${power})`, "warn", 3500);
      });
    }
    if ($("btn-all5-release")) {
      $("btn-all5-release").addEventListener("click", async () => {
        const res = await apiPost("/api/hand", { action: "thumb_mid_ring_release" });
        if (res.ok) showToast("[临时] 已卸力并松开中指、无名指与大拇指小关节", "info", 2800);
      });
    }
    if ($("slider-thumb-aux")) {
      $("slider-thumb-aux").addEventListener("input", () => {
        $("val-thumb-aux").textContent = $("slider-thumb-aux").value;
      });
      $("slider-thumb-aux").addEventListener("change", () => {
        apiPost("/api/hand", { action: "set_finger", finger_idx: 1, pos: Number($("slider-thumb-aux").value), time_ms: 450 });
      });
    }
    if ($("slider-thumb-flex")) {
      $("slider-thumb-flex").addEventListener("input", () => {
        $("val-thumb-flex").textContent = $("slider-thumb-flex").value;
      });
      $("slider-thumb-flex").addEventListener("change", () => {
        apiPost("/api/hand", { action: "set_finger", finger_idx: 0, pos: Number($("slider-thumb-flex").value), time_ms: 450 });
      });
    }
    if ($("slider-index-flex")) {
      $("slider-index-flex").addEventListener("input", () => {
        $("val-index-flex").textContent = $("slider-index-flex").value;
      });
      $("slider-index-flex").addEventListener("change", () => {
        apiPost("/api/hand", { action: "set_finger", finger_idx: 2, pos: Number($("slider-index-flex").value), time_ms: 400 });
      });
    }
    if ($("slider-mid-flex")) {
      $("slider-mid-flex").addEventListener("input", () => {
        $("val-mid-flex").textContent = $("slider-mid-flex").value;
      });
      $("slider-mid-flex").addEventListener("change", () => {
        apiPost("/api/hand", { action: "set_finger", finger_idx: 3, pos: Number($("slider-mid-flex").value), time_ms: 400 });
      });
    }
    if ($("btn-save-thumb-prep")) {
      $("btn-save-thumb-prep").addEventListener("click", async () => {
        const ch0 = Number($("slider-thumb-flex").value);
        const ch1 = Number($("slider-thumb-aux").value);
        const res = await apiPost("/api/hand", { action: "save_thumb_prep", ch0, ch1 });
        if (res.ok) showToast(`已保存大拇指预备位 [ch0=${ch0}, ch1=${ch1}]`, "success");
      });
    }
    $("btn-hand-open").addEventListener("click", () => apiPost("/api/hand", { action: "open" }));
    $("btn-hand-latch").addEventListener("click", () => apiPost("/api/hand", { action: "close_latch" }));
    $("btn-hand-twist").addEventListener("click", () => apiPost("/api/hand", { action: "twist_once" }));
    $("btn-hand-lift").addEventListener("click", () => apiPost("/api/hand", { action: "release_lift" }));

    // Recording & Idle Frame Filter
    $("chk-idle-filter").addEventListener("change", async () => {
      const enabled = $("chk-idle-filter").checked;
      await apiPost("/api/record/config", { idle_filter_enabled: enabled });
      showToast(`静止帧自动过滤已${enabled ? "开启" : "关闭"}`, "info");
    });
    $("btn-rec-start").addEventListener("click", async () => {
      const res = await apiPost("/api/record/start", {
        idle_filter_enabled: $("chk-idle-filter").checked,
      });
      if (res.ok) showToast("开始 15 Hz 网页遥操演示录制", "info");
    });
    $("btn-rec-save").addEventListener("click", async () => {
      $("btn-rec-save").disabled = true;
      const res = await apiPost("/api/record/stop", { save: true });
      if (res.ok) {
        showToast(res.data?.status?.last_saved_msg || "成功保存为 LeRobot 演示！", "success", 4500);
        loadTrainCommand();
      }
    });
    $("btn-rec-discard").addEventListener("click", async () => {
      const res = await apiPost("/api/record/stop", { save: false });
      if (res.ok) showToast("已丢弃本次临时录制（无残留）", "warn");
    });

    $("btn-copy-train").addEventListener("click", async () => {
      const txt = $("train-cmd-code").textContent || "";
      try {
        await navigator.clipboard.writeText(txt);
        showToast("已复制 RTX 5070 lerobot-train 训练命令！", "success");
      } catch {
        showToast("浏览器剪贴板受限，请手动选中命令复制", "warn");
      }
    });

    // Global Keyboard Shortcuts (suppressed when typing or modal open)
    window.addEventListener("keydown", (ev) => {
      if (state.modalOpen) {
        if (ev.key === "Escape") {
          ev.preventDefault();
          closeRealModal();
        }
        return;
      }

      const tag = (ev.target && ev.target.tagName) || "";
      const isEditable =
        tag === "INPUT" ||
        tag === "TEXTAREA" ||
        tag === "SELECT" ||
        (ev.target && ev.target.isContentEditable);
      if (isEditable) return;

      if (ev.code === "Space") {
        ev.preventDefault();
        apiPost("/api/estop").then((res) => {
          if (res.ok) showToast("快捷键 Space 触发 E-STOP 全局急停！", "error", 4500);
        });
        return;
      }

      const keyMap = {
        KeyW: "dx:+1",
        KeyS: "dx:-1",
        KeyA: "dy:+1",
        KeyD: "dy:-1",
        KeyR: "dz:+1",
        KeyF: "dz:-1",
        KeyQ: "dyaw:+1",
        KeyE: "dyaw:-1",
      };
      if (keyMap[ev.code]) {
        ev.preventDefault();
        performJog(keyMap[ev.code]);
      }
    });
  }

  async function loadTrainCommand() {
    try {
      const data = await apiGet("/api/train/command");
      if (data && data.command) {
        $("train-cmd-code").textContent = data.command;
      }
    } catch {
      $("train-cmd-code").textContent = "无法获取训练命令，请检查服务端状态";
    }
  }

  async function pollLoop() {
    try {
      const s = await apiGet("/api/state");
      renderState(s);
    } catch {
      // ignore transient poll glitch
    }
    setTimeout(pollLoop, 200);
  }

  // ==================== Init ====================
  buildJointSliders();
  bindEvents();
  loadTrainCommand();
  pollLoop();
})();
