// Blurt Dictation Cascade v2 (hardened protocol):
// Concrete state model covering:
//   - Stage 1 M4a remote HTTP with serve_loading(True)/finally serve_loading(False) protecting CPUWatch
//   - Privacy redlines blocking cloud escalation on private apps or sensitive text
//   - Consensus early-exit skipping Stage 3 cloud (0 cloud bytes)
//   - Cross-process Track B bridge requiring exact takeId match AND TTL <= 45s
module dictation_cascade_v2 {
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

  action startTake(priv: bool, sec: bool, gapSec: int): bool = all {
    phase == "Idle" or phase == "Done" or phase == "Failed",
    phase' = "Stage1M4a",
    appPrivate' = priv,
    hasSecret' = sec,
    loadingSinceSet' = true,
    waitedSec' = 0,
    cpuIdleSec' = 0,
    serverKilled' = false,
    cloudBytesSent' = 0,
    stage1Consensus' = false,
    takeId' = takeId + 1,
    bridgeSourceId' = bridgeSourceId,
    bridgeAgeSec' = bridgeAgeSec + gapSec,
    trackBUsed' = false,
    trackBMatchedTake' = 0,
    trackBUsedAge' = 0,
  }

  action waitM4aTick = all {
    phase == "Stage1M4a",
    waitedSec < 15,
    waitedSec' = waitedSec + 1,
    cpuIdleSec' = if (loadingSinceSet and waitedSec < 90) 0 else cpuIdleSec + 1,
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

  action stage2Decide(localConverged: bool): bool = {
    val canEscalateCloud = not(localConverged) and not(stage1Consensus) and not(appPrivate) and not(hasSecret)
    all {
      phase == "Stage2Omni",
      phase' = if (canEscalateCloud) "Stage3Cloud" else "Polishing",
      cloudBytesSent' = if (canEscalateCloud) 16000 else cloudBytesSent,
      appPrivate' = appPrivate,
      hasSecret' = hasSecret,
      loadingSinceSet' = loadingSinceSet,
      waitedSec' = waitedSec,
      cpuIdleSec' = cpuIdleSec,
      serverKilled' = serverKilled,
      stage1Consensus' = stage1Consensus,
      takeId' = takeId,
      bridgeSourceId' = bridgeSourceId,
      bridgeAgeSec' = bridgeAgeSec + 2,
      trackBUsed' = trackBUsed,
      trackBMatchedTake' = trackBMatchedTake,
      trackBUsedAge' = trackBUsedAge,
    }
  }

  action stage3Finish = all {
    phase == "Stage3Cloud",
    phase' = "Polishing",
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
    bridgeAgeSec' = bridgeAgeSec + 2,
    trackBUsed' = trackBUsed,
    trackBMatchedTake' = trackBMatchedTake,
    trackBUsedAge' = trackBUsedAge,
  }

  action finishPolish = {
    val validBridge = (bridgeSourceId == takeId) and (bridgeAgeSec <= 45)
    all {
      phase == "Polishing",
      trackBUsed' = validBridge,
      trackBMatchedTake' = if (validBridge) bridgeSourceId else 0,
      trackBUsedAge' = if (validBridge) bridgeAgeSec else 0,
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
  }

  action step = any {
    nondet priv = oneOf(Set(true, false))
    nondet sec = oneOf(Set(true, false))
    nondet gap = oneOf(Set(1, 10, 60))
    startTake(priv, sec, gap),
    waitM4aTick,
    nondet cons = oneOf(Set(true, false))
    m4aFinish(cons),
    nondet conv = oneOf(Set(true, false))
    stage2Decide(conv),
    stage3Finish,
    finishPolish,
  }

  val invNoCloudLeak = (appPrivate or hasSecret) implies (cloudBytesSent == 0)
  val invConsensusSkipsCloud = stage1Consensus implies (cloudBytesSent == 0)
  val invNoFalseCpuWatchKill = (waitedSec <= 15) implies not(serverKilled)
  val invNoStaleCrossTakeTrackB = trackBUsed implies (trackBMatchedTake == takeId and trackBUsedAge <= 45)
  val invLoadingClearedWhenNotStage1 = (phase != "Stage1M4a") implies not(loadingSinceSet)
  val invAll =
    invNoCloudLeak and invConsensusSkipsCloud and invNoFalseCpuWatchKill and
    invNoStaleCrossTakeTrackB and invLoadingClearedWhenNotStage1

  // Reachability witness (expected to FAIL in vf.json -> proves Done is reachable, not vacuous!)
  val witnessNeverReachesDone = (phase != "Done")
}
