require("dotenv").config();
const path = require("path");
const fs = require("fs");
const { spawn } = require("child_process");
const express = require("express");
const mongoose = require("mongoose");
const jwt = require("jsonwebtoken");
const bcrypt = require("bcryptjs");
const cors = require("cors");
const multer = require("multer");
const { EventSource } = require("eventsource");
const { User, Keyword, VoiceSample, DetectionLog, Setting } = require("./models");

const PORT = process.env.PORT || 5000;
const AI_URL = process.env.AI_URL || "http://127.0.0.1:8001";
const JWT_SECRET = process.env.JWT_SECRET || "dev-secret-change-me";
// v2 uses its own database: the old version's data stays untouched in fewshot_kws
const MONGO_URI = process.env.MONGO_URI || "mongodb://127.0.0.1:27017/fewshot_kws_v2";
const SAMPLES_DIR = path.join(__dirname, "..", "Embeddings", "samples");

const app = express();
app.use(cors({ origin: ["http://localhost:5173", "http://127.0.0.1:5173"] })); // dashboard only
app.use(express.json());
const upload = multer({ storage: multer.memoryStorage(), limits: { fileSize: 10 * 1024 * 1024 } });

// ---- auth -------------------------------------------------------------
// Single-user local app: there is no login, every request is the local admin.
// That is only safe because the server listens on 127.0.0.1 (see the bottom).
function auth() {
  return (req, _res, next) => {
    req.user = { id: "000000000000000000000000", name: "Local", email: "local@dev", role: "admin" };
    next();
  };
}

app.post("/api/auth/register", async (req, res) => {
  const { name, email, password } = req.body;
  if (!name || !email || !password || password.length < 6)
    return res.status(400).json({ error: "name, email, password (6+ chars) required" });
  if (await User.findOne({ email })) return res.status(409).json({ error: "email already registered" });
  const role = (await User.countDocuments()) === 0 ? "admin" : "student"; // first user is admin
  const user = await User.create({ name, email, password: await bcrypt.hash(password, 10), role });
  res.json({ token: sign(user), user: publicUser(user) });
});

app.post("/api/auth/login", async (req, res) => {
  const user = await User.findOne({ email: req.body.email || "" });
  if (!user || !(await bcrypt.compare(req.body.password || "", user.password)))
    return res.status(401).json({ error: "invalid credentials" });
  res.json({ token: sign(user), user: publicUser(user) });
});

app.get("/api/auth/me", auth(), async (req, res) => res.json(req.user));

const sign = (u) => jwt.sign({ id: u._id, name: u.name, email: u.email, role: u.role }, JWT_SECRET, { expiresIn: "7d" });
const publicUser = (u) => ({ id: u._id, name: u.name, email: u.email, role: u.role });

// ---- keywords ----------------------------------------------------------
app.get("/api/keywords", auth(), async (req, res) => {
  const filter = req.user.role === "admin" ? {} : { user: req.user.id };
  res.json(await Keyword.find(filter).populate("user", "name email"));
});

app.post("/api/keywords", auth(), upload.array("files", 10), async (req, res) => {
  try {
    const { name } = req.body;
    if (!name || !req.files || req.files.length < 3)
      return res.status(400).json({ error: "keyword name + 3-10 wav samples required" });
    if (await Keyword.findOne({ name })) return res.status(409).json({ error: "keyword exists" });

    const form = new FormData();
    form.append("keyword", name);
    form.append("user_id", req.user.id);
    for (const f of req.files)
      form.append("files", new Blob([f.buffer], { type: "audio/wav" }), f.originalname || "s.wav");
    const r = await fetch(`${AI_URL}/enroll`, { method: "POST", body: form });
    if (!r.ok) return res.status(502).json({ error: "AI service enroll failed", detail: await r.text() });
    const info = await r.json();

    const kw = await Keyword.create({
      name, user: req.user.id, threshold: info.speaker_threshold,
      nSamples: req.files.length,
      action: req.body.actionType ? { type: req.body.actionType, target: req.body.actionTarget } : undefined,
    });
    fs.mkdirSync(SAMPLES_DIR, { recursive: true });
    await Promise.all(req.files.map((f, i) => {
      const p = path.join(SAMPLES_DIR, `${kw._id}_${i}.wav`);
      fs.writeFileSync(p, f.buffer);
      return VoiceSample.create({ keyword: kw._id, audioPath: p });
    }));
    res.json({ keyword: kw, enrollInfo: info });
  } catch (e) {
    console.error(e);
    res.status(500).json({ error: e.message });
  }
});

app.patch("/api/keywords/:id", auth(), async (req, res) => {
  const kw = await Keyword.findById(req.params.id);
  if (!kw) return res.status(404).json({ error: "not found" });
  if (String(kw.user) !== req.user.id && req.user.role !== "admin")
    return res.status(403).json({ error: "forbidden" });

  // thresholds are automatic and a phrase IS its words, so the only editable
  // property left is the action it runs
  if (req.body.action) kw.action = req.body.action;
  await kw.save();
  res.json(kw);
});

app.delete("/api/keywords/:id", auth(), async (req, res) => {
  const kw = await Keyword.findById(req.params.id);
  if (!kw) return res.status(404).json({ error: "not found" });
  if (String(kw.user) !== req.user.id && req.user.role !== "admin")
    return res.status(403).json({ error: "forbidden" });
  await fetch(`${AI_URL}/keywords/${encodeURIComponent(kw.name)}`, { method: "DELETE" });
  // deleting a keyword deletes its voice recordings too, not just the DB rows
  for (const s of await VoiceSample.find({ keyword: kw._id })) fs.rmSync(s.audioPath, { force: true });
  await VoiceSample.deleteMany({ keyword: kw._id });
  await kw.deleteOne();
  res.json({ deleted: kw.name });
});

// ---- listening / AI proxy ----------------------------------------------
for (const ep of ["start", "stop"])
  app.post(`/api/listen/${ep}`, auth(), async (_req, res) =>
    res.json(await (await fetch(`${AI_URL}/listen/${ep}`, { method: "POST" })).json()));

app.get("/api/listen/status", auth(), async (_req, res) =>
  res.json(await (await fetch(`${AI_URL}/listen/status`)).json()));

app.get("/api/ai/health", async (_req, res) => {
  try { res.json(await (await fetch(`${AI_URL}/health`)).json()); }
  catch { res.status(502).json({ status: "ai_service_down" }); }
});

// ---- logs & analytics ----------------------------------------------------
app.get("/api/logs", auth(), async (req, res) =>
  res.json(await DetectionLog.find().sort({ timestamp: -1 }).limit(Number(req.query.limit) || 100)));

app.get("/api/analytics", auth(), async (_req, res) => {
  const [byStatus, byKeyword, byDay, latency] = await Promise.all([
    DetectionLog.aggregate([{ $group: { _id: "$status", n: { $sum: 1 }, avgConf: { $avg: "$confidence" } } }]),
    DetectionLog.aggregate([{ $match: { status: "detected" } }, { $group: { _id: "$keyword", n: { $sum: 1 } } }, { $sort: { n: -1 } }]),
    DetectionLog.aggregate([{ $group: { _id: { $dateToString: { format: "%Y-%m-%d", date: "$timestamp" } }, detections: { $sum: { $cond: [{ $eq: ["$status", "detected"] }, 1, 0] } }, rejections: { $sum: { $cond: [{ $ne: ["$status", "detected"] }, 1, 0] } }, speakerRejections: { $sum: { $cond: [{ $eq: ["$status", "rejected_speaker"] }, 1, 0] } } } }, { $sort: { _id: 1 } }]),
    DetectionLog.aggregate([{ $group: { _id: null, avg: { $avg: "$latencyMs" }, max: { $max: "$latencyMs" } } }]),
  ]);
  res.json({ byStatus, byKeyword, byDay, latency: latency[0] || {} });
});

// ---- settings ------------------------------------------------------------
app.get("/api/settings", auth(), async (_req, res) => res.json(await Setting.find()));
app.patch("/api/settings", auth("admin"), async (req, res) => {
  const { key, value } = req.body;
  res.json(await Setting.findOneAndUpdate({ key }, { value }, { upsert: true, new: true }));
});

// ---- detection actions -----------------------------------------------------
async function runAction(kwName) {
  const kw = await Keyword.findOne({ name: kwName });
  const a = kw && kw.action;
  if (!a || !a.type || a.type === "none") return null;
  try {
    if (a.type === "open_app") spawn(a.target, { detached: true, shell: true, stdio: "ignore" }).unref();
    else if (a.type === "open_url") spawn("cmd", ["/c", "start", "", a.target], { detached: true, stdio: "ignore" }).unref();
    else if (a.type === "note" || a.type === "attendance") {
      const target = path.join(__dirname, "..", "Database", a.type === "note" ? "notes.txt" : "attendance.csv");
      fs.mkdirSync(path.dirname(target), { recursive: true });
      fs.appendFileSync(target, a.type === "note"
        ? `[${new Date().toISOString()}] ${a.target || kwName}\n`
        : `${new Date().toISOString()},${kwName}\n`);
    }
    return a.type;
  } catch (e) {
    console.error("action failed:", e.message);
    return `failed:${a.type}`;
  }
}

// ---- subscribe to AI detection events, persist to Mongo --------------------
function subscribeEvents() {
  const es = new EventSource(`${AI_URL}/events`);
  es.onmessage = async (m) => {
    try {
      const e = JSON.parse(m.data);
      if (!e.status || e.status === "connected") return;
      const actionRun = e.status === "detected" ? await runAction(e.keyword) : null;
      await DetectionLog.create({
        keyword: e.keyword || e.best_match, status: e.status, confidence: e.confidence,
        speakerScore: e.speaker_score, speakerThreshold: e.speaker_threshold,
        arbitrated: e.arbitrated, runnerUp: e.runner_up, reason: e.reason,
        durationS: e.duration_s, transcript: e.transcript, explanation: e.explanation,
        euclidean: e.euclidean, threshold: e.threshold, latencyMs: e.latency_ms,
        actionRun, timestamp: e.timestamp,
      });
    } catch (err) { console.error("event handling:", err.message); }
  };
  es.onerror = () => { es.close(); setTimeout(subscribeEvents, 5000); }; // AI service may be down; retry
}

app.use((err, _req, res, next) => {
  if (err instanceof multer.MulterError)
    return res.status(413).json({ error: err.message });
  next(err);
});

mongoose.connect(MONGO_URI).then(() => {
  app.listen(PORT, "127.0.0.1", () => console.log(`Backend on http://localhost:${PORT} (AI: ${AI_URL})`));
  subscribeEvents();
});
