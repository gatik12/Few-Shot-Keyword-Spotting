// Presentation only: the AI service makes every decision and says why.
import { useEffect, useRef, useState } from "react";

const AI = "http://127.0.0.1:8001";
const TAKES = 5;
const MIN_TAKES = 3;
const WAVE_BARS = 48;

async function request(path, options) {
  const r = await fetch(`${AI}${path}`, {
    ...options,
    signal: AbortSignal.timeout(90000),
  });
  if (!r.ok) {
    const body = await r.json().catch(() => ({}));
    throw new Error(
      typeof body.detail === "string"
        ? body.detail
        : `Request failed (${r.status}). Please try again.`,
    );
  }
  return r.json();
}

function form(values) {
  const fd = new FormData();
  Object.entries(values).forEach(([k, v]) =>
    (Array.isArray(v) ? v : [v]).forEach((x) => fd.append(k, String(x))),
  );
  return fd;
}

// Same normalisation as the service, so "heard exactly" here agrees with it.
const words = (t) =>
  (t || "")
    .toUpperCase()
    .replace(/[^\p{L}\p{N}\p{M}]+/gu, " ")
    .trim();

function Switch({ checked, onChange, label, disabled }) {
  return (
    <button
      role="switch"
      aria-checked={checked}
      aria-label={label}
      disabled={disabled}
      className={"switch" + (checked ? " on" : "")}
      onClick={() => onChange(!checked)}
    >
      <span className="knob" />
    </button>
  );
}

function Waveform({ levels, active }) {
  return (
    <div className={"wave" + (active ? " active" : "")} aria-hidden="true">
      {Array.from({ length: WAVE_BARS }, (_, i) => (
        <span
          key={i}
          style={{ height: `${Math.min(100, 8 + (levels[i] ?? 0) * 420)}%` }}
        />
      ))}
    </div>
  );
}

function VoiceMeter({ score, threshold }) {
  if (score == null) return null;
  const pass = score >= threshold;
  return (
    <div className="meter">
      <div className="meter-head">
        <span>Voice match</span>
        <span className={pass ? "pass" : "fail"}>
          {pass ? "Your voice" : "Different voice"} · {score.toFixed(2)}
          <em> / needs {threshold.toFixed(2)}</em>
        </span>
      </div>
      <div className="meter-track" aria-hidden="true">
        <div
          className={"meter-fill " + (pass ? "pass" : "fail")}
          style={{ width: `${Math.max(0, Math.min(1, score)) * 100}%` }}
        />
        <i className="meter-thr" style={{ left: `${threshold * 100}%` }} />
      </div>
    </div>
  );
}

const LABEL = {
  detected: "Detected",
  rejected_speaker: "Wrong voice",
  rejected_ambiguous: "Too close to call",
  rejected_unknown: "Not your phrase",
  no_keywords: "Nothing enrolled",
};

function sentence(e) {
  if (e.status === "detected") return "Right words, right voice.";
  if (e.status === "rejected_speaker")
    return "Right words — but not the enrolled voice.";
  if (e.status === "rejected_ambiguous") return e.explanation;
  if (e.status === "no_keywords") return "Enroll a phrase first.";
  if (e.reason === "words") return `Different words: ${e.explanation}.`;
  if (e.reason === "no_words") return "No words were heard.";
  if (e.reason === "length") return `Wrong length: ${e.explanation}.`;
  return e.explanation || "Not an enrolled phrase.";
}

function Decision({ event: e, detailed }) {
  return (
    <article className={"event " + e.status}>
      <div className="event-top">
        <span className="tag">{LABEL[e.status] || e.status}</span>
        {e.timestamp && (
          <time dateTime={e.timestamp}>
            {new Date(e.timestamp).toLocaleTimeString()}
          </time>
        )}
      </div>
      <h3>{e.keyword || e.best_match || "—"}</h3>
      {e.transcript != null && (
        <p className="heard">
          Heard: <q>{e.transcript ? e.transcript.toLowerCase() : "nothing"}</q>
        </p>
      )}
      <p>{sentence(e)}</p>
      {detailed && (
        <>
          <VoiceMeter score={e.speaker_score} threshold={e.speaker_threshold} />
          <div className="event-foot">
            {e.duration_s != null && `${e.duration_s} s of speech`}
            {e.latency_ms != null && ` · decided in ${e.latency_ms} ms`}
          </div>
        </>
      )}
    </article>
  );
}

function EnrollResult({ info, onClose }) {
  const misheard = info.misheard || [];
  return (
    <div className="quality" role="status">
      <div className="row between">
        <div className="eyebrow">Enrollment complete</div>
        <button className="ghost" onClick={onClose}>
          Close
        </button>
      </div>
      <h3>“{info.keyword}” is ready</h3>
      <div className="quality-gate">
        <strong>It will listen for exactly these words</strong>
        <ul className="hint listen-for">
          {info.references.map((r) => (
            <li key={r}>{r.toLowerCase()}</li>
          ))}
        </ul>
        <p className="hint">
          One extra, missing or different word is rejected — “can you please
          pass me…” is not “can you pass me…”.
        </p>
      </div>
      <div className="quality-gate">
        <strong>What it heard in each take</strong>
        <ol className="hint">
          {info.transcripts.map((t, i) => (
            <li key={i} className={misheard.includes(i) ? "warn-text" : ""}>
              {t ? t.toLowerCase() : "(nothing)"}
              {misheard.includes(i) && " — misheard, not used for the words"}
            </li>
          ))}
        </ol>
      </div>
      <div className="quality-gate">
        <strong>Your voice</strong>
        <p className="hint">
          Take consistency: {info.speaker_consistency.join(" · ")}. Voice match
          needed to fire: {info.speaker_threshold.toFixed(2)}, set automatically
          from your takes.
        </p>
      </div>
      {info.similar_to?.length > 0 && (
        <p className="card-warning">
          Very close to “{info.similar_to.join("”, “")}”. Both will still be
          told apart word by word, but say each one clearly.
        </p>
      )}
    </div>
  );
}

export default function App() {
  const [theme, setTheme] = useState(
    () =>
      localStorage.getItem("theme") ||
      (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light"),
  );
  const [health, setHealth] = useState(null);
  const [offline, setOffline] = useState(false);
  const [connected, setConnected] = useState(false);
  const [keywords, setKeywords] = useState({});
  const [devices, setDevices] = useState([]);
  const [name, setName] = useState("");
  const [takes, setTakes] = useState([]);
  const [rec, setRec] = useState(null); // {slot, state, levels, test}
  const [busy, setBusy] = useState("");
  const [status, setStatus] = useState(null);
  const [result, setResult] = useState(null);
  const [testResult, setTestResult] = useState(null);
  const [armed, setArmed] = useState(false);
  const [detections, setDetections] = useState([]);
  const [detailed, setDetailed] = useState(true);
  const [announcement, setAnnouncement] = useState("");
  const busyRef = useRef(false);
  const nameField = useRef(null);

  const listening = !!health?.listening;
  const blocked = !!busy || !!rec;

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    localStorage.setItem("theme", theme);
  }, [theme]);

  async function refresh() {
    try {
      const [k, h, d] = await Promise.all([
        request("/keywords"),
        request("/health"),
        request("/devices"),
      ]);
      setKeywords(k);
      setHealth(h);
      setDevices(d.devices ?? []);
      setOffline(false);
    } catch {
      setOffline(true);
    }
  }

  useEffect(() => {
    refresh();
    const poll = setInterval(async () => {
      if (busyRef.current) return;
      try {
        setHealth(await request("/health"));
        setOffline(false);
      } catch {
        setOffline(true);
      }
    }, 5000);
    const es = new EventSource(`${AI}/events`);
    es.onopen = () => {
      setConnected(true);
      refresh();
    };
    es.onerror = () => setConnected(false);
    es.onmessage = (m) => {
      let e;
      try {
        e = JSON.parse(m.data);
      } catch {
        return;
      }
      if (e.record) {
        setRec((r) =>
          r && {
            ...r,
            state: e.record,
            levels: [...r.levels, e.level].slice(-WAVE_BARS),
          },
        );
        return;
      }
      if (e.listener === "armed") return setArmed(true);
      if (e.listener === "error") {
        setArmed(false);
        setStatus({ kind: "error", text: `Microphone stopped: ${e.message}` });
        return;
      }
      if (!LABEL[e.status] || e.status === "no_keywords") return;
      setDetections((d) => [e, ...d].slice(0, 40));
      setAnnouncement(`${LABEL[e.status]}. ${sentence(e)}`);
    };
    return () => {
      clearInterval(poll);
      es.close();
    };
  }, []);

  async function act(label, fn) {
    if (busyRef.current) return;
    busyRef.current = true;
    setBusy(label);
    setStatus(null);
    try {
      return await fn();
    } catch (e) {
      setStatus({
        kind: "error",
        text:
          e instanceof TypeError
            ? "Could not reach the AI service. Check it is running, then retry."
            : e.message,
      });
    } finally {
      busyRef.current = false;
      setBusy("");
    }
  }

  async function recordTake(slot) {
    if (blocked) return;
    setStatus(null);
    setRec({ slot, state: "calibrating", levels: [], test: false });
    try {
      const take = await request("/record", { method: "POST" });
      setTakes((prev) => {
        const next = [...prev];
        if (slot == null) next.push(take);
        else {
          if (next[slot])
            request(`/takes/${next[slot].take_id}`, { method: "DELETE" }).catch(
              () => {},
            );
          next[slot] = take;
        }
        return next;
      });
    } catch (e) {
      setStatus({ kind: "error", text: e.message });
    } finally {
      setRec(null);
    }
  }

  async function testOnce() {
    if (blocked) return;
    setStatus(null);
    setTestResult(null);
    setRec({ slot: null, state: "calibrating", levels: [], test: true });
    try {
      const r = await request("/test", { method: "POST" });
      setTestResult(r);
      setAnnouncement(`Test: ${LABEL[r.status]}. ${sentence(r)}`);
    } catch (e) {
      setStatus({ kind: "error", text: e.message });
    } finally {
      setRec(null);
    }
  }

  function removeTake(i) {
    const t = takes[i];
    if (t) request(`/takes/${t.take_id}`, { method: "DELETE" }).catch(() => {});
    setTakes((prev) => prev.filter((_, j) => j !== i));
  }

  async function enroll() {
    const phrase = name.trim();
    if (!phrase || takes.length < MIN_TAKES) return;
    if (
      Object.hasOwn(keywords, phrase) &&
      !window.confirm(`Replace the existing “${phrase}” with these takes?`)
    )
      return;
    await act("Creating your phrase…", async () => {
      const info = await request("/enroll", {
        method: "POST",
        body: form({ keyword: phrase, take_ids: takes.map((t) => t.take_id) }),
      });
      setResult(info);
      setTakes([]);
      setName("");
      await refresh();
      setAnnouncement(`Enrolled ${phrase}.`);
    });
  }

  function reRecord(kw) {
    setName(kw);
    setTakes([]);
    setResult(null);
    nameField.current?.focus();
    document.getElementById("enroll").scrollIntoView({ block: "start" });
  }

  async function toggleListen(on) {
    await act(on ? "Starting…" : "Stopping…", async () => {
      const r = await request(`/listen/${on ? "start" : "stop"}`, {
        method: "POST",
      });
      setArmed(false);
      setHealth((h) => ({ ...h, listening: r.listening }));
      await refresh();
    });
  }

  async function setting(path, values) {
    await act("Updating…", async () => {
      await request(path, { method: "POST", body: form(values) });
      await refresh();
    });
  }

  const typed = words(name);
  const counts = detections.reduce(
    (c, e) => ({ ...c, [e.status]: (c[e.status] || 0) + 1 }),
    {},
  );
  const recLabel = !rec
    ? ""
    : rec.state === "calibrating"
      ? "Measuring the room — stay quiet…"
      : rec.state === "speech"
        ? "Hearing you — finish the phrase naturally"
        : rec.state === "done"
          ? "Working out what you said…"
          : "Speak now";
  const recordingView = rec && (
    <div className="recording" role="status">
      <Waveform levels={rec.levels} active={rec.state === "speech"} />
      <span>{recLabel}</span>
    </div>
  );

  return (
    <main className="app">
      <a className="skip-link" href="#enroll">
        Skip to enrollment
      </a>
      <header className="topbar">
        <div className="brand">
          <svg viewBox="0 0 32 32" aria-hidden="true">
            <path d="M6 13v6m5-11v16m5-21v26m5-21v16m5-11v6" />
          </svg>
          <span>
            Keyword Spotting <small>ON-DEVICE VOICE STUDIO</small>
          </span>
        </div>
        <div className="theme-control">
          <span>{theme === "dark" ? "Dark" : "Light"}</span>
          <Switch
            checked={theme === "dark"}
            label="Dark mode"
            onChange={(v) => setTheme(v ? "dark" : "light")}
          />
        </div>
      </header>

      <div className="intro">
        <div>
          <div className="eyebrow">A FEW TAKES. ONE VOICE. EXACT WORDS.</div>
          <h1>Your words. Your voice.</h1>
          <p>
            Teach it a phrase in any language. It fires only for those exact
            words, spoken by you.
          </p>
        </div>
        <span className="privacy-note">
          Runs on this laptop
          <br />
          <strong>No cloud</strong>
        </span>
      </div>

      <div className="health-strip" aria-label="System status">
        <span>
          <i
            className={
              "dot " + (offline ? "bad" : health?.models_warm ? "good" : "")
            }
          />
          {offline
            ? "Service offline"
            : !health
              ? "Connecting…"
              : health.models_warm
                ? "Models ready"
                : "Loading models"}
        </span>
        {health?.asr_model && (
          <span>
            <i className="dot good" />
            Speech: Whisper {health.asr_model}
            <small>{health.asr_device === "cuda" ? "GPU" : "CPU"}</small>
          </span>
        )}
        <span>
          <i
            className={
              "dot " + (health?.speaker_verification ? "good" : "warn")
            }
          />
          Voice check {health?.speaker_verification ? "on" : "off"}
          <small>{health?.speaker_model}</small>
        </span>
        <span className="mic-status">
          {health?.mic || "Microphone pending"}
          {health?.capture_sr != null && (
            <small>{(health.capture_sr / 1000).toFixed(1)} kHz</small>
          )}
        </span>
      </div>

      {offline && (
        <div className="banner warn" role="alert">
          <div>
            <strong>The AI service is unreachable.</strong>
            <p>Start it with START.bat, then retry.</p>
          </div>
          <button className="pill" onClick={refresh}>
            Retry
          </button>
        </div>
      )}
      {!offline && health && !connected && (
        <div className="banner warn" role="status">
          Live results disconnected. Reconnecting…
        </div>
      )}
      <div className="sr-only" role="status" aria-live="polite">
        {announcement}
      </div>
      {(status || busy) && (
        <div role="status" className={"banner " + (status?.kind || "info")}>
          <span>{busy || status.text}</span>
          {!busy && (
            <button className="ghost" onClick={() => setStatus(null)}>
              Dismiss
            </button>
          )}
        </div>
      )}

      <div className="workspace">
        {/* 01 -- enroll */}
        <section className="panel" id="enroll" aria-labelledby="enroll-heading">
          <div className="section-heading">
            <span className="step-number">01</span>
            <div>
              <h2 id="enroll-heading">Enroll a phrase</h2>
              <p className="hint">Type it, then say it {TAKES} times.</p>
            </div>
          </div>
          <label className="field-label" htmlFor="phrase">
            Your phrase
          </label>
          <input
            ref={nameField}
            id="phrase"
            className="field"
            placeholder="e.g. can you pass me the bottle"
            value={name}
            disabled={blocked}
            onChange={(e) => setName(e.target.value)}
          />
          {Object.hasOwn(keywords, name.trim()) && (
            <p className="warn-text">
              Already enrolled — enrolling again replaces it.
            </p>
          )}

          <div className="capture-guide">
            <svg
              className="progress-ring"
              viewBox="0 0 56 56"
              role="img"
              aria-label={`${takes.length} of ${TAKES} takes`}
            >
              <circle cx="28" cy="28" r="23" />
              <circle
                className="progress"
                cx="28"
                cy="28"
                r="23"
                pathLength="100"
                strokeDasharray={`${(Math.min(takes.length, TAKES) * 100) / TAKES} 100`}
              />
              <text x="28" y="33">
                {takes.length}/{TAKES}
              </text>
            </svg>
            <div>
              <strong>
                {takes.length >= TAKES
                  ? "Ready to enroll"
                  : `Take ${takes.length + 1} of ${TAKES}`}
              </strong>
              <p>
                {takes.length === 0
                  ? "Press record, wait for “Speak now”, say the whole phrase."
                  : "Same words, your normal voice. Check what it heard below."}
              </p>
            </div>
          </div>

          <div className="row">
            <button
              className="pill"
              onClick={() => recordTake()}
              disabled={blocked || listening || offline || takes.length >= 10}
            >
              {rec && !rec.test && rec.slot == null
                ? "Recording…"
                : `Record take ${takes.length + 1}`}
            </button>
            <button
              className="pill primary"
              onClick={enroll}
              disabled={
                blocked ||
                listening ||
                offline ||
                !name.trim() ||
                takes.length < MIN_TAKES
              }
            >
              {busy.startsWith("Creating") ? "Enrolling…" : "Enroll phrase"}
            </button>
          </div>
          {listening && (
            <p className="hint">Stop listening to record new takes.</p>
          )}
          {rec && !rec.test && recordingView}

          <div className="takes">
            {takes.map((t, i) => {
              const exact = typed && words(t.transcript) === typed;
              const warn = t.clipped
                ? "Too loud — move back a little."
                : t.quiet
                  ? "Very quiet — move closer."
                  : !t.transcript
                    ? "No words heard — record again."
                    : "";
              return (
                <div
                  className={"take filled" + (warn || !exact ? " flagged" : "")}
                  key={t.take_id}
                >
                  <div className="row between">
                    <strong>Take {i + 1}</strong>
                    <span>{t.duration.toFixed(2)} s</span>
                  </div>
                  <p className="heard">
                    Heard: <q>{t.transcript ? t.transcript.toLowerCase() : "—"}</q>{" "}
                    {typed && (exact ? "✓" : "≠ your phrase")}
                  </p>
                  {warn && <p className="warn-text">{warn}</p>}
                  <div className="row">
                    <button
                      className="ghost"
                      disabled={blocked || listening}
                      onClick={() => recordTake(i)}
                    >
                      Re-record
                    </button>
                    <button
                      className="ghost"
                      disabled={blocked}
                      onClick={() => removeTake(i)}
                    >
                      Remove
                    </button>
                  </div>
                </div>
              );
            })}
          </div>
          <p className="hint">
            A take marked “≠ your phrase” was heard as different words. It still
            teaches your voice, but not the words — re-record it for the best
            result. At least {MIN_TAKES} takes; {TAKES} recommended.
          </p>
          {result && (
            <EnrollResult info={result} onClose={() => setResult(null)} />
          )}
        </section>

        {/* 02 -- phrases */}
        <section className="panel" aria-labelledby="phrases-heading">
          <div className="section-heading">
            <span className="step-number">02</span>
            <div>
              <h2 id="phrases-heading">Enrolled phrases</h2>
              <p className="hint">Exact words, your voice — no tuning needed.</p>
            </div>
            <span className="count-badge">{Object.keys(keywords).length}</span>
          </div>
          {!Object.keys(keywords).length && (
            <div className="empty-state">
              <strong>Nothing enrolled yet.</strong>
              <p>1. Type a phrase. 2. Record five takes. 3. Start listening.</p>
            </div>
          )}
          <div className="kw-list">
            {Object.entries(keywords).map(([kw, info]) => (
              <article className="kw" key={kw}>
                <div className="kw-top">
                  <h3>{kw}</h3>
                  <span className="tag ok-tag">Enrolled</span>
                </div>
                <div className="badges">
                  <span className="tag">✓ Words</span>
                  <span className="tag">✓ Voice</span>
                  <span className="tag">{info.language}</span>
                </div>
                <p className="kw-meta">
                  Listens for:{" "}
                  {info.references.map((r) => r.toLowerCase()).join(" / ")}
                  <br />
                  {info.n_samples} takes · about {info.duration_mean} s · voice
                  match needs {info.speaker_threshold.toFixed(2)}
                  <br />
                  {info.mic_id || "unknown microphone"} ·{" "}
                  {new Date(info.created).toLocaleString()}
                </p>
                {info.misheard?.length > 0 && (
                  <p className="card-warning">
                    {info.misheard.length} take
                    {info.misheard.length > 1 ? "s were" : " was"} misheard at
                    enrollment. Re-record if detection feels unreliable.
                  </p>
                )}
                <div className="row card-actions">
                  <button
                    className="pill small"
                    disabled={blocked}
                    onClick={() => reRecord(kw)}
                  >
                    Re-record
                  </button>
                  <button
                    className="ghost"
                    disabled={blocked || offline}
                    onClick={() =>
                      window.confirm(`Remove “${kw}”?`) &&
                      act("Removing…", async () => {
                        await request(`/keywords/${encodeURIComponent(kw)}`, {
                          method: "DELETE",
                        });
                        await refresh();
                      })
                    }
                  >
                    Remove
                  </button>
                </div>
              </article>
            ))}
          </div>
          <details className="explainer">
            <summary>How it decides</summary>
            <div className="gate-diagram">
              <span>Exact words</span>
              <b>→</b>
              <span>Your voice</span>
              <b>→</b>
              <span>Detected</span>
            </div>
            <p className="hint">
              Whisper writes down what was said. It must match your phrase word
              for word — one extra, missing or different word is a rejection.
              Then ECAPA checks the voice against your takes. Both run on this
              laptop.
            </p>
          </details>
          <details className="settings">
            <summary>Settings</summary>
            <div className="gate-toggle">
              <div>
                <strong>Require my voice</strong>
                <p>
                  {health?.speaker_verification
                    ? "Only your voice fires a phrase."
                    : "Off — anyone saying the exact words fires it."}
                </p>
              </div>
              <Switch
                checked={!!health?.speaker_verification}
                disabled={blocked || !health || offline}
                label="Require my voice"
                onChange={(enabled) =>
                  setting("/settings/speaker_verification", { enabled })
                }
              />
            </div>
            <label className="device">
              <span>Microphone</span>
              <select
                disabled={listening || blocked || offline}
                value={devices.find((d) => d.name === health?.mic)?.index ?? ""}
                onChange={(e) =>
                  setting("/devices/select", { index: Number(e.target.value) })
                }
              >
                <option value="" disabled>
                  Select a microphone
                </option>
                {devices.map((d) => (
                  <option key={d.index} value={d.index}>
                    {d.name}
                    {d.is_default ? " (default)" : ""}
                  </option>
                ))}
              </select>
            </label>
            <p className="hint">
              Enroll and listen on the same microphone.
            </p>
          </details>
        </section>

        {/* 03 -- live */}
        <section className="panel live-panel" aria-labelledby="live-heading">
          <div className="section-heading">
            <span className="step-number">03</span>
            <div>
              <h2 id="live-heading">Live detection</h2>
              <p className="hint">Every decision, with what was heard.</p>
            </div>
            <div className="live-ctl">
              <span className={"dot " + (listening ? "live good" : "")} />
              <span>
                {offline
                  ? "Offline"
                  : listening
                    ? armed
                      ? "Listening"
                      : "Calibrating"
                    : "Idle"}
              </span>
            </div>
          </div>
          <div className="live-toolbar">
            <button
              className="pill primary"
              disabled={
                offline ||
                !health ||
                !!rec ||
                (!listening && !Object.keys(keywords).length)
              }
              onClick={() => toggleListen(!listening)}
            >
              {listening ? "Stop listening" : "Start listening"}
            </button>
            <button
              className="pill"
              disabled={
                blocked || listening || offline || !Object.keys(keywords).length
              }
              onClick={testOnce}
            >
              {rec?.test ? "Testing…" : "Test once"}
            </button>
          </div>
          {listening && !armed && (
            <div className="calibrating" role="status">
              Measuring the room — stay quiet for a moment…
            </div>
          )}
          {listening && armed && (
            <p className="hint">Say your phrase whenever you like.</p>
          )}
          {rec?.test && recordingView}
          {testResult && (
            <div className="test-result">
              <div className="row between">
                <h3>Test result</h3>
                <button className="ghost" onClick={() => setTestResult(null)}>
                  Clear
                </button>
              </div>
              <Decision event={testResult} detailed />
            </div>
          )}
          <div className="session">
            <div className="stats">
              <div className="stat">
                <b>{counts.detected || 0}</b>
                <span>Detected</span>
              </div>
              <div className="stat">
                <b>{(counts.rejected_unknown || 0) + (counts.rejected_ambiguous || 0)}</b>
                <span>Different words</span>
              </div>
              <div className="stat accent">
                <b>{counts.rejected_speaker || 0}</b>
                <span>Wrong voice</span>
              </div>
            </div>
          </div>
          <div className="row between feed-heading">
            <h3>Recent activity</h3>
            <label className="detail-toggle">
              <input
                type="checkbox"
                checked={detailed}
                onChange={(e) => setDetailed(e.target.checked)}
              />
              Details
            </label>
          </div>
          {!detections.length && (
            <div className="empty-state">
              <span className="empty-symbol" aria-hidden="true">
                ◎
              </span>
              <strong>
                {listening ? "Ready for your phrase" : "Nothing yet"}
              </strong>
              <p>
                {listening
                  ? "Everything it hears is shown here, with the reason."
                  : "Start listening to see decisions as they happen."}
              </p>
            </div>
          )}
          <div className="events">
            {detections.map((e, i) => (
              <Decision key={`${e.timestamp}-${i}`} event={e} detailed={detailed} />
            ))}
          </div>
        </section>
      </div>
      <footer>Few-shot phrase spotting · Whisper + ECAPA · on this laptop</footer>
    </main>
  );
}
