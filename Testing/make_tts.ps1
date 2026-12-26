# Regenerates Testing\tts\: the target phrase, 8 near-misses, unrelated sentences
# and a second phrase pair, spoken by the two built-in Windows voices (David,
# Zira) at five speaking rates. Realistic connected speech for the benchmarks,
# which single-word Speech Commands clips glued together are not.
#   powershell -ExecutionPolicy Bypass -File Testing\make_tts.ps1
Add-Type -AssemblyName System.Speech
$out = Join-Path $PSScriptRoot "tts"
New-Item -ItemType Directory -Force $out | Out-Null
$phrases = [ordered]@{
  "target"       = "can you pass me the bottle"
  "nm_please"    = "can you please pass me the bottle"
  "nm_this"      = "can you pass me this"
  "nm_that"      = "can you pass me that"
  "nm_trailing"  = "can you pass me the bottle please"
  "nm_could"     = "could you pass me the bottle"
  "nm_water"     = "can you pass me the water"
  "nm_short"     = "pass me the bottle"
  "nm_canI"      = "can I pass you the bottle"
  "other_time"   = "what time is it"
  "other_lights" = "turn on the lights"
  "t2_open"      = "open the door"
  "t2_close"     = "close the door"
}
$fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000,
  [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, [System.Speech.AudioFormat.AudioChannel]::Mono)
foreach ($voice in "Microsoft David Desktop", "Microsoft Zira Desktop") {
  $tag = if ($voice -like "*David*") { "david" } else { "zira" }
  foreach ($k in $phrases.Keys) {
    foreach ($rate in -2, -1, 0, 1, 2) {
      $s = New-Object System.Speech.Synthesis.SpeechSynthesizer
      $s.SelectVoice($voice); $s.Rate = $rate
      $s.SetOutputToWaveFile((Join-Path $out ("{0}__{1}__r{2}.wav" -f $tag, $k, ($rate + 2))), $fmt)
      $s.Speak($phrases[$k]); $s.Dispose()
    }
  }
}
Write-Host "wrote $((Get-ChildItem $out -Filter *.wav).Count) clips to $out"
