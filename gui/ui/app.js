(() => {
  "use strict";

  const tauri = window.__TAURI__ || {};
  const invoke = tauri.core && tauri.core.invoke;
  const listen = tauri.event && tauri.event.listen;
  const $ = (id) => document.getElementById(id);

  const el = {
    orb: $("orb"),
    sidePlatform: $("side-platform"),
    sideSub: $("side-sub"),
    sideStatusPill: $("side-status-pill"),
    sideStatusText: $("side-status-text"),
    envNote: $("env-note"),
    stepper: $("stepper"),
    checkBanner: $("check-banner"),
    checkIcon: $("check-icon"),
    checkTitle: $("check-title"),
    checkDetail: $("check-detail"),
    checkList: $("check-list"),
    llmPreset: $("llm-preset"),
    llmUrl: $("llm-url"),
    llmApiKey: $("llm-api-key"),
    llmModel: $("llm-model"),
    langMode: $("lang-mode"),
    weatherUnit: $("weather-unit"),
    weatherCity: $("weather-city"),
    discordId: $("discord-id"),
    discordSecret: $("discord-secret"),
    optInstall: $("opt-install-system"),
    optInstallHint: $("opt-install-hint"),
    optVenv: $("opt-venv"),
    optRecreate: $("opt-recreate"),
    optModels: $("opt-models"),
    optHypr: $("opt-hyprland"),
    hyprOption: $("hyprland-option"),
    btnRun: $("btn-run"),
    btnSave: $("btn-save"),
    btnCheck: $("btn-check"),
    runHint: $("run-hint"),
    setupLog: $("setup-log"),
    logBadge: $("log-badge"),
    logProgress: $("log-progress"),
    controlLog: $("control-log"),
    controlBadge: $("control-badge"),
    btnStart: $("btn-start"),
    btnInterrupt: $("btn-interrupt"),
    btnRescan: $("btn-rescan"),
    toast: $("toast"),
    sideStatus: $("side-status"),
  };

  const state = {
    busy: false,
    status: null,
    formInitialized: false,
    lastSetupOk: null,
    toastTimer: null,
  };

  const PRESET_URLS = ["http://127.0.0.1:8080/v1", "http://127.0.0.1:11434/v1", "http://127.0.0.1:1234/v1", "https://api.openai.com/v1"];

  // ---------------------------------------------------------------- helpers
  function checkMap(status) {
    const map = {};
    for (const c of (status && status.checks) || []) map[c.id] = c;
    return map;
  }

  function worst(statuses) {
    if (statuses.includes("fail")) return "fail";
    if (statuses.includes("warn")) return "warn";
    return "pass";
  }

  function stripAnsi(text) {
    return String(text == null ? "" : text).replace(/\x1b\[[0-9;]*m/g, "");
  }

  function errText(error) {
    if (error == null) return "Unknown error";
    if (typeof error === "string") return error;
    if (error.message) return error.message;
    try { return JSON.stringify(error); } catch (_) { return String(error); }
  }

  function showToast(message, isBad = false) {
    el.toast.textContent = message;
    el.toast.classList.toggle("bad", isBad);
    el.toast.classList.add("show");
    clearTimeout(state.toastTimer);
    state.toastTimer = setTimeout(() => el.toast.classList.remove("show"), 3800);
  }

  function appendLog(target, line, maxLines = 600) {
    const text = stripAnsi(line);
    if (target.dataset.fresh === "1") {
      target.textContent = "";
      target.dataset.fresh = "0";
    }
    const atBottom = target.scrollHeight - target.scrollTop - target.clientHeight < 60;
    target.textContent += (target.textContent ? "\n" : "") + text;
    const lines = target.textContent.split("\n");
    if (lines.length > maxLines) {
      target.textContent = lines.slice(lines.length - maxLines).join("\n");
    }
    if (atBottom) target.scrollTop = target.scrollHeight;
  }

  function setBadge(node, text, tone = "") {
    node.textContent = text;
    node.className = "badge" + (tone ? " " + tone : "");
  }

  // ---------------------------------------------------------------- tabs
  document.querySelectorAll(".tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach((b) => {
        b.classList.remove("active");
        b.setAttribute("aria-selected", "false");
      });
      document.querySelectorAll(".panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      btn.setAttribute("aria-selected", "true");
      const panel = $("tab-" + btn.dataset.tab);
      if (panel) panel.classList.add("active");
      if (btn.dataset.tab === "control") refreshStatus(false);
    });
  });

  // ---------------------------------------------------------------- form wiring
  function syncPresetFromUrl() {
    const url = (el.llmUrl.value || "").trim().replace(/\/+$/, "");
    if (!url) return;
    const match = PRESET_URLS.find((p) => p.replace(/\/+$/, "").toLowerCase() === url.toLowerCase());
    el.llmPreset.value = match || "__custom";
  }

  el.llmPreset.addEventListener("change", () => {
    if (el.llmPreset.value !== "__custom") {
      el.llmUrl.value = el.llmPreset.value;
    } else {
      el.llmUrl.focus();
      el.llmUrl.select();
    }
  });
  el.llmUrl.addEventListener("input", syncPresetFromUrl);

  function updateSubOptions() {
    el.optRecreate.disabled = !el.optVenv.checked;
    el.optRecreate.closest(".option").classList.toggle("disabled", !el.optVenv.checked);
    el.optInstall.closest(".option").classList.toggle("disabled", el.optInstall.disabled);
  }
  el.optVenv.addEventListener("change", updateSubOptions);
  el.optInstall.addEventListener("change", updateSubOptions);

  function fillFormOnce(status) {
    if (state.formInitialized || !status) return;
    const cfg = status.config || {};
    const platform = status.platform || {};
    el.llmUrl.value = cfg.llm_url || "http://127.0.0.1:8080/v1";
    el.llmModel.value = cfg.llm_model || "";
    el.langMode.value = ["auto", "en", "pl"].includes(cfg.lang_mode) ? cfg.lang_mode : "auto";
    el.weatherUnit.value = cfg.weather_unit === "fahrenheit" ? "fahrenheit" : "celsius";
    el.weatherCity.value = cfg.weather_city || "";
    el.llmApiKey.placeholder = cfg.llm_api_key_set
      ? "Saved — leave blank to keep current"
      : "Leave blank if not needed";
    el.discordId.placeholder = cfg.discord_configured
      ? "Saved — leave blank to keep current"
      : "Leave blank to keep disabled";
    syncPresetFromUrl();

    const isLinux = platform.system === "Linux";
    el.hyprOption.classList.toggle("hidden", !isLinux);
    if (isLinux) el.optHypr.checked = platform.hyprland === "yes";

    const map = checkMap(status);
    const missingMpv = map.mpv && map.mpv.status === "fail";
    if (!platform.package_manager) {
      el.optInstall.disabled = true;
      el.optInstall.checked = false;
      el.optInstallHint.textContent = "No supported package manager found — install mpv/Python tools manually (see README).";
    } else if (missingMpv) {
      el.optInstall.checked = true;
      el.optInstallHint.textContent = `Runs ${platform.package_manager} to install mpv and helpers (may prompt for sudo).`;
    } else {
      el.optInstall.checked = false;
      el.optInstallHint.textContent = `Required tools look present. Tick to run ${platform.package_manager} anyway.`;
    }
    updateSubOptions();
    state.formInitialized = true;
  }

  function collectOptions(saveOnly) {
    const options = {};
    const hyprChecked = el.optHypr.checked && !el.hyprOption.classList.contains("hidden");
    if (saveOnly) {
      options.skip_system = true;
      options.skip_venv = true;
      options.skip_models = true;
      options.skip_integrations = true;
    } else {
      options.skip_system = !el.optInstall.checked;
      if (el.optInstall.checked && !el.optInstall.disabled) options.install_system = true;
      options.skip_venv = !el.optVenv.checked;
      if (el.optVenv.checked && el.optRecreate.checked) options.recreate_venv = true;
      options.skip_models = !el.optModels.checked;
      options.skip_integrations = !hyprChecked;
      if (hyprChecked) options.with_hyprland = true;
    }
    const trimmed = (v) => (v || "").trim();
    if (trimmed(el.llmUrl.value)) options.llm_url = trimmed(el.llmUrl.value);
    if (trimmed(el.llmApiKey.value)) options.llm_api_key = trimmed(el.llmApiKey.value);
    options.llm_model = trimmed(el.llmModel.value);
    options.lang_mode = el.langMode.value;
    options.weather_unit = el.weatherUnit.value;
    options.weather_city = trimmed(el.weatherCity.value);
    if (trimmed(el.discordId.value)) options.discord_client_id = trimmed(el.discordId.value);
    if (trimmed(el.discordSecret.value)) options.discord_client_secret = trimmed(el.discordSecret.value);
    return options;
  }

  // ---------------------------------------------------------------- rendering
  function renderStepper(map) {
    const groups = {
      system: ["platform", "mpv", "espeak", "curl"],
      venv: ["venv", "packages", "piper"],
      models: ["models.tts", "models.stt", "models.keywords"],
      config: ["config", "config.legacy", "llm", "discord", "bargein"],
      ready: Object.keys(map),
    };
    el.stepper.querySelectorAll("li").forEach((item) => {
      const ids = groups[item.dataset.step] || [];
      const statuses = ids.map((id) => map[id] && map[id].status).filter(Boolean);
      const level = worst(statuses);
      item.classList.remove("done", "warn", "fail");
      item.classList.add(level === "pass" ? "done" : level);
    });
  }

  function renderBanner(status, map) {
    const checks = status.checks || [];
    const fails = checks.filter((c) => c.status === "fail");
    const warns = checks.filter((c) => c.status === "warn");
    const passes = checks.filter((c) => c.status === "pass").length;
    const banner = el.checkBanner;
    banner.classList.remove("hidden", "ok", "warn", "bad");

    let tone, icon, title, detail;
    if (fails.length) {
      tone = "bad"; icon = "✖"; title = "Setup needs attention";
      detail = `${fails.length} blocking issue${fails.length === 1 ? "" : "s"} · ${warns.length} warning${warns.length === 1 ? "" : "s"} · ${passes} checks passed`;
    } else if (warns.length) {
      tone = "warn"; icon = "▲"; title = "Mostly ready";
      detail = `${passes} checks passed · ${warns.length} warning${warns.length === 1 ? "" : "s"}`;
    } else {
      tone = "ok"; icon = "✓"; title = "All checks passed";
      detail = `${passes} checks passed — Jarvis is ready to launch.`;
    }
    banner.classList.add(tone);
    el.checkIcon.textContent = icon;
    el.checkTitle.textContent = title;
    el.checkDetail.textContent = detail;

    el.checkList.textContent = "";
    const attention = [...fails, ...warns].slice(0, 6);
    for (const check of attention) {
      const li = document.createElement("li");
      li.className = check.status;
      const tag = document.createElement("span");
      tag.className = "tag";
      tag.textContent = check.status === "fail" ? "FAIL" : "WARN";
      const label = document.createElement("b");
      label.textContent = check.label;
      const detailNode = document.createElement("span");
      detailNode.className = "detail";
      detailNode.textContent = check.detail;
      li.append(tag, label, detailNode);
      el.checkList.append(li);
    }

    el.sideStatusPill.classList.remove("ok", "warn", "bad");
    el.sideStatusPill.classList.add(tone === "ok" ? "ok" : tone === "bad" ? "bad" : "warn");
    el.sideStatusPill.textContent = tone === "ok" ? "Healthy" : tone === "bad" ? "Action needed" : "Warnings";
    el.sideStatusText.textContent = fails.length
      ? "Run the setup wizard or review the highlighted checks below."
      : warns.length
        ? "Optional items or the LLM server need attention."
        : "Everything Jarvis needs is installed and configured.";
    el.orb.classList.toggle("alert", fails.length > 0);
  }

  function setMetric(id, value, level, detail) {
    const node = $(id);
    node.classList.remove("ok", "warn", "bad");
    if (level) node.classList.add(level);
    $("ctrl-" + id.replace(/^m-/, "")).textContent = value;
    const detailNode = $("ctrl-" + id.replace(/^m-/, "") + "-d");
    if (detailNode) detailNode.textContent = detail || "";
  }

  function renderControl(status, map) {
    const platform = status.platform || {};
    const cfg = status.config || {};
    setMetric("m-platform", (platform.distro || platform.system || "Unknown").toUpperCase(), "ok",
      `${platform.session || "desktop"}${platform.hyprland ? " · Hyprland" : ""} · ${platform.arch || ""}`);
    const venv = map.venv;
    setMetric("m-venv", venv && venv.status === "pass" ? "READY" : "MISSING", venv && venv.status === "pass" ? "ok" : "bad",
      map.packages ? map.packages.detail : (venv ? venv.detail : ""));
    const voices = map["models.tts"];
    setMetric("m-voices", voices && voices.status === "pass" ? "READY" : "MISSING", voices && voices.status === "pass" ? "ok" : "bad",
      voices ? voices.detail : "");
    const sttLevel = worst(["models.stt", "models.keywords"].map((id) => (map[id] && map[id].status) || "pass"));
    setMetric("m-models", sttLevel === "pass" ? "READY" : "INCOMPLETE", sttLevel === "pass" ? "ok" : "bad",
      map["models.stt"] ? map["models.stt"].detail : "");
    const configCheck = map.config;
    setMetric("m-config", configCheck && configCheck.status === "pass" ? "SAVED" : "MISSING", configCheck && configCheck.status === "pass" ? "ok" : "bad",
      `${cfg.lang_mode || "auto"} · ${cfg.weather_unit || "celsius"}${cfg.weather_city ? " · " + cfg.weather_city : ""}`);
    const llm = map.llm;
    const llmOk = llm && llm.status === "pass";
    setMetric("m-llm", llmOk ? "ONLINE" : "OFFLINE", llmOk ? "ok" : "warn",
      `${cfg.llm_url || ""}${llm && !llmOk ? " — " + llm.detail : ""}`);
  }

  function renderStatus(status) {
    const platform = status.platform || {};
    el.sidePlatform.textContent = `${platform.distro || platform.system || "Unknown"} · ${platform.arch || ""}`;
    el.sideSub.textContent = platform.package_manager
      ? `${platform.session || "desktop"} · ${platform.package_manager}`
      : `${platform.session || "desktop"} · no package manager`;
    const map = checkMap(status);
    renderStepper(map);
    renderBanner(status, map);
    renderControl(status, map);
    fillFormOnce(status);
  }

  function setPreviewMode() {
    el.envNote.textContent = "Preview mode";
    el.sidePlatform.textContent = "Browser preview";
    el.sideSub.textContent = "Desktop bridge unavailable";
    el.sideStatusPill.textContent = "Preview";
    el.sideStatusText.textContent = "Open this UI through the Tauri desktop app to run setup.";
    el.checkBanner.classList.add("hidden");
  }

  // ---------------------------------------------------------------- backend calls
  async function refreshStatus(manual = false) {
    if (!invoke) {
      setPreviewMode();
      if (manual) showToast("Desktop bridge unavailable in browser preview.", true);
      return;
    }
    if (manual) el.btnCheck.disabled = true;
    try {
      const status = await invoke("wizard_check");
      state.status = status;
      renderStatus(status);
      if (manual) showToast(status.ok ? "Health check passed." : "Health check completed with findings.");
    } catch (error) {
      el.sideStatusPill.classList.remove("ok", "warn");
      el.sideStatusPill.classList.add("bad");
      el.sideStatusPill.textContent = "Error";
      el.sideStatusText.textContent = errText(error);
      if (manual) showToast(errText(error), true);
      setBadge(el.logBadge, "ERROR", "bad");
    } finally {
      if (manual) el.btnCheck.disabled = false;
    }
  }

  function setBusy(busy, saveOnly = false) {
    state.busy = busy;
    el.orb.classList.toggle("busy", busy);
    for (const button of [el.btnRun, el.btnSave, el.btnCheck, el.btnStart, el.btnInterrupt, el.btnRescan]) {
      if (button) button.disabled = busy;
    }
    if (busy) {
      el.logProgress.hidden = false;
      setBadge(el.logBadge, "RUNNING", "busy");
      el.runHint.textContent = "Wizard is running — this can take several minutes if installing packages or models.";
      el.setupLog.dataset.fresh = "1";
    } else {
      el.logProgress.hidden = true;
      el.runHint.textContent = "Nothing runs until you press the button.";
      if (state.lastSetupOk === true) setBadge(el.logBadge, saveOnly ? "SAVED" : "DONE", "ok");
      else if (state.lastSetupOk === false) setBadge(el.logBadge, "CHECK", "warn");
      else setBadge(el.logBadge, "IDLE", "");
    }
  }

  async function runSetup(saveOnly = false) {
    if (state.busy) return;
    if (!invoke) {
      showToast("Desktop bridge unavailable in browser preview. Run setup_wizard.py from a terminal.", true);
      return;
    }
    const options = collectOptions(saveOnly);
    state.lastSetupOk = null;
    setBusy(true, saveOnly);
    el.setupLog.textContent = saveOnly
      ? "▶ Saving configuration only…\n"
      : "▶ Running Jarvis setup wizard…\n";
    // Keep the first header line, then treat appended lines as fresh stream.
    el.setupLog.dataset.fresh = "0";
    try {
      const message = await invoke("run_wizard", { options });
      const clean = stripAnsi(message || "Setup finished.");
      appendLog(el.setupLog, "\n" + clean);
      const ok = !/warning|error/i.test(clean);
      state.lastSetupOk = ok;
      setBadge(el.logBadge, ok ? (saveOnly ? "SAVED" : "DONE") : "CHECK", ok ? "ok" : "warn");
      showToast(clean, !ok);
    } catch (error) {
      state.lastSetupOk = false;
      appendLog(el.setupLog, "\n✖ " + errText(error));
      setBadge(el.logBadge, "ERROR", "bad");
      showToast(errText(error), true);
    } finally {
      setBusy(false, saveOnly);
      await refreshStatus(false);
    }
  }

  async function startJarvis() {
    if (!invoke) { showToast("Desktop bridge unavailable in browser preview.", true); return; }
    el.btnStart.disabled = true;
    try {
      const message = await invoke("start_jarvis");
      setBadge(el.controlBadge, "LIVE", "ok");
      el.controlLog.dataset.fresh = "1";
      appendLog(el.controlLog, message || "Jarvis started.");
      showToast(message || "Jarvis started.");
    } catch (error) {
      setBadge(el.controlBadge, "ERROR", "bad");
      appendLog(el.controlLog, "✖ " + errText(error));
      showToast(errText(error), true);
    } finally {
      el.btnStart.disabled = false;
    }
  }

  async function interruptJarvis() {
    if (!invoke) { showToast("Desktop bridge unavailable in browser preview.", true); return; }
    try {
      const message = await invoke("interrupt_jarvis");
      setBadge(el.controlBadge, "BARGE-IN", "warn");
      appendLog(el.controlLog, "⚡ " + (message || "Interrupted."));
      showToast(message || "Interrupted.");
    } catch (error) {
      appendLog(el.controlLog, "✖ " + errText(error));
      showToast(errText(error), true);
    }
  }

  // ---------------------------------------------------------------- events
  el.btnRun.addEventListener("click", () => runSetup(false));
  el.btnSave.addEventListener("click", () => runSetup(true));
  el.btnCheck.addEventListener("click", () => refreshStatus(true));
  el.btnRescan.addEventListener("click", () => refreshStatus(true));
  el.btnStart.addEventListener("click", startJarvis);
  el.btnInterrupt.addEventListener("click", interruptJarvis);

  if (listen) {
    listen("setup-log", (event) => appendLog(el.setupLog, event.payload));
    listen("setup-done", (event) => {
      state.lastSetupOk = !!event.payload;
      appendLog(el.setupLog, event.payload
        ? "\n✔ Setup finished successfully."
        : "\n▲ Setup finished with warnings or errors — review the output above.");
    });
    listen("jarvis-log", (event) => appendLog(el.controlLog, event.payload));
    el.envNote.textContent = "Desktop bridge ready";
  } else {
    setPreviewMode();
  }

  updateSubOptions();
  refreshStatus(false);
})();
