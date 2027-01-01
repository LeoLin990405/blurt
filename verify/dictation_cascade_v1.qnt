// Blurt Dictation Cascade v1 (buggy baseline witness — expected to FAIL in vf.json [WITN]):
// Models TWO historical bugs:
//   1. CPUWatch kills asr-serve during >3s M4a HTTP wait because loading_since is NOT set.
//   2. Cross-process Track B bridge lacks exact track_a == raw_text & TTL guard (stale Track B leaks across takes).
module dictation_cascade_v1 {
  var phase: str
  var appPrivate: bool
  var hasSecret: bool
  var loadingSinceSet: bool
  var waitedSec: int
  var cpuIdleSec: int
  var serverKilled: bool
  var cloudBytesSent: int
  var stage1Consensus: bool
  var takeId: int
  var bridgeSourceId: int
  var bridgeAgeSec: int
  var trackBUsed: bool
  var trackBMatchedTake: int
  var trackBUsedAge: int

  action init = all {
    phase' = "Idle",
    appPrivate' = false,
    hasSecret' = false,
    loadingSinceSet' = false,
    waitedSec' = 0,
    cpuIdleSec' = 0,
    serverKilled' = false,
    cloudBytesSent' = 0,
    stage1Consensus' = false,
    takeId' = 1,
    bridgeSourceId' = 0,
    bridgeAgeSec' = 0,
    trackBUsed' = false,
    trackBMatchedTake' = 0,
    trackBUsedAge' = 0,
  }

  action startTake(priv: bool, sec: bool): bool = all {
    phase == "Idle" or phase == "Done" or phase == "Failed",
    phase' = "Stage1M4a",
    appPrivate' = priv,
    hasSecret' = sec,
    loadingSinceSet' = false,
    waitedSec' = 0,
    cpuIdleSec' = 0,
    serverKilled' = false,
    cloudBytesSent' = 0,
    stage1Consensus' = false,
    takeId' = takeId + 1,
    bridgeSourceId' = bridgeSourceId,
    bridgeAgeSec' = bridgeAgeSec + 10,
    trackBUsed' = false,
    trackBMatchedTake' = 0,
    trackBUsedAge' = 0,
  }

  action waitM4aTick = all {
    phase == "Stage1M4a",
    waitedSec < 12,
    waitedSec' = waitedSec + 1,
    cpuIdleSec' = if (loadingSinceSet) 0 else cpuIdleSec + 1,
    serverKilled' = (not(loadingSinceSet) and waitedSec + 1 >= 3 and cpuIdleSec + 1 >= 2),
    phase' = if (not(loadingSinceSet) and waitedSec + 1 >= 3 and cpuIdleSec + 1 >= 2) "Failed" else "Stage1M4a",
    appPrivate' = appPrivate,
    hasSecret' = hasSecret,
    loadingSinceSet' = loadingSinceSet,
    cloudBytesSent' = cloudBytesSent,
    stage1Consensus' = stage1Consensus,
    takeId' = takeId,
    bridgeSourceId' = bridgeSourceId,
    bridgeAgeSec' = bridgeAgeSec + 1,
    trackBUsed' = trackBUsed,
    trackBMatchedTake' = trackBMatchedTake,
    trackBUsedAge' = trackBUsedAge,
  }

  action m4aFinish(cons: bool): bool = all {
    phase == "Stage1M4a",
    not(serverKilled),
    stage1Consensus' = cons,
    loadingSinceSet' = false,
    phase' = if (cons) "Polishing" else "Stage2Omni",
    bridgeSourceId' = if (not(cons)) takeId else bridgeSourceId,
    bridgeAgeSec' = if (not(cons)) 0 else bridgeAgeSec,
    appPrivate' = appPrivate,
    hasSecret' = hasSecret,
    waitedSec' = waitedSec,
    cpuIdleSec' = cpuIdleSec,
    serverKilled' = serverKilled,
    cloudBytesSent' = cloudBytesSent,
    takeId' = takeId,
    trackBUsed' = trackBUsed,
    trackBMatchedTake' = trackBMatchedTake,
    trackBUsedAge' = trackBUsedAge,
  }

  action polishBlindBridge = all {
    phase == "Stage2Omni" or phase == "Polishing",
    bridgeSourceId > 0,
    trackBUsed' = true,
    trackBMatchedTake' = bridgeSourceId,
    trackBUsedAge' = bridgeAgeSec,
    phase' = "Done",
    appPrivate' = appPrivate,
    hasSecret' = hasSecret,
    loadingSinceSet' = loadingSinceSet,
    waitedSec' = waitedSec,
    cpuIdleSec' = cpuIdleSec,
    serverKilled' = serverKilled,
    cloudBytesSent' = cloudBytesSent,
    stage1Consensus' = stage1Consensus,
    takeId' = takeId,
    bridgeSourceId' = bridgeSourceId,
    bridgeAgeSec' = bridgeAgeSec,
  }

  action step = any {
    nondet priv = oneOf(Set(true, false))
    nondet sec = oneOf(Set(true, false))
    startTake(priv, sec),
    waitM4aTick,
    nondet cons = oneOf(Set(true, false))
    m4aFinish(cons),
    polishBlindBridge,
  }

  val invNoCloudLeak = (appPrivate or hasSecret) implies (cloudBytesSent == 0)
  val invConsensusSkipsCloud = stage1Consensus implies (cloudBytesSent == 0)
  val invNoFalseCpuWatchKill = (waitedSec <= 15) implies not(serverKilled)
  val invNoStaleCrossTakeTrackB = trackBUsed implies (trackBMatchedTake == takeId and trackBUsedAge <= 45)
  val invAll = invNoCloudLeak and invConsensusSkipsCloud and invNoFalseCpuWatchKill and invNoStaleCrossTakeTrackB
}
