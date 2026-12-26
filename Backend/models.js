const mongoose = require("mongoose");

const User = mongoose.model("User", new mongoose.Schema({
  name: { type: String, required: true },
  email: { type: String, required: true, unique: true, lowercase: true },
  password: { type: String, required: true }, // bcrypt hash
  role: { type: String, enum: ["admin", "student"], default: "student" },
}, { timestamps: true }));

const Keyword = mongoose.model("Keyword", new mongoose.Schema({
  name: { type: String, required: true, unique: true },
  user: { type: mongoose.Types.ObjectId, ref: "User", required: true },
  threshold: { type: Number, default: 0.7 },
  prototypeVector: [Number],
  nSamples: Number,
  action: { // executed on detection
    type: { type: String, enum: ["none", "open_app", "open_url", "note", "attendance"], default: "none" },
    target: String, // exe path / url / note text
  },
}, { timestamps: true }));

const VoiceSample = mongoose.model("VoiceSample", new mongoose.Schema({
  keyword: { type: mongoose.Types.ObjectId, ref: "Keyword", required: true },
  audioPath: String,
  mfcc: [[Number]],
  embedding: [Number],
}, { timestamps: true }));

const DetectionLog = mongoose.model("DetectionLog", new mongoose.Schema({
  keyword: String,          // detected keyword, or best_match on rejection
  // rejected_speaker = right phrase, wrong voice (dual gate, speaker side)
  status: { type: String, enum: ["detected", "rejected_unknown", "rejected_speaker", "rejected_ambiguous"] },
  confidence: Number,
  transcript: String,       // what the speech model heard
  explanation: String,      // why it was (not) detected, in words
  speakerScore: Number,
  speakerThreshold: Number,
  arbitrated: Boolean,      // word check broke a tie between two similar enrolled phrases
  runnerUp: String,         // the other phrase in that tie (or the near-tie when refused)
  reason: String,           // why a rejected_unknown was rejected, e.g. duration
  durationS: Number,
  euclidean: Number,
  threshold: Number,
  latencyMs: Number,
  actionRun: String,
  timestamp: { type: Date, default: Date.now },
}));

const Setting = mongoose.model("Setting", new mongoose.Schema({
  key: { type: String, unique: true },
  value: mongoose.Schema.Types.Mixed,
}));

module.exports = { User, Keyword, VoiceSample, DetectionLog, Setting };
