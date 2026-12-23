package com.wallportal.facetracker

import kotlin.math.hypot

data class PoseGateDecision(
    val accepted: Vec3?,
    val rejectedJump: Boolean,
)

/**
 * Quality-based replacement for a hard speed clamp. A single implausible jump
 * is held back, but two consistent fast measurements confirm real rapid
 * movement instead of rejecting the user's motion forever. After a long gap
 * the next valid measurement is accepted as a fresh reacquisition.
 */
class PoseGate(
    private val maxSpeedMps: Float = 1.8f,
    private val allowanceM: Float = 0.08f,
    private val reacquireResetMs: Long = 700L,
    private val confirmationFrames: Int = 2,
    private val consistentDistanceM: Float = 0.35f,
) {
    private var lastAccepted: Vec3? = null
    private var lastAcceptedAtMs = 0L
    private var pending: Vec3? = null
    private var pendingCount = 0

    fun reset() {
        lastAccepted = null
        lastAcceptedAtMs = 0L
        pending = null
        pendingCount = 0
    }

    fun evaluate(candidate: Vec3?, nowMs: Long): PoseGateDecision {
        if (candidate == null) {
            return PoseGateDecision(null, rejectedJump = false)
        }
        val previous = lastAccepted
        val ageMs = nowMs - lastAcceptedAtMs
        if (previous == null || ageMs > reacquireResetMs) {
            accept(candidate, nowMs)
            return PoseGateDecision(candidate, rejectedJump = false)
        }
        val dtSec = (ageMs.coerceAtLeast(33L) / 1000f)
        val allowed = maxSpeedMps * dtSec + allowanceM
        val distance = distance(candidate, previous)
        if (distance <= allowed) {
            accept(candidate, nowMs)
            return PoseGateDecision(candidate, rejectedJump = false)
        }
        val priorPending = pending
        if (priorPending != null && distance(candidate, priorPending) <= consistentDistanceM) {
            pendingCount += 1
        } else {
            pending = candidate
            pendingCount = 1
        }
        if (pendingCount >= confirmationFrames) {
            accept(candidate, nowMs)
            return PoseGateDecision(candidate, rejectedJump = false)
        }
        return PoseGateDecision(null, rejectedJump = true)
    }

    private fun accept(value: Vec3, nowMs: Long) {
        lastAccepted = value
        lastAcceptedAtMs = nowMs
        pending = null
        pendingCount = 0
    }

    private fun distance(a: Vec3, b: Vec3): Float {
        val dx = a.x - b.x
        val dy = a.y - b.y
        val dz = a.z - b.z
        return hypot(hypot(dx.toDouble(), dy.toDouble()), dz.toDouble()).toFloat()
    }
}
