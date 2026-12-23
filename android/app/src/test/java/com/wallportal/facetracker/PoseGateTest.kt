package com.wallportal.facetracker

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class PoseGateTest {
    private fun v(x: Float, y: Float = 0f, z: Float = 2f) = Vec3(x, y, z)

    @Test
    fun acceptsContinuousMotionWithinSpeedBudget() {
        val gate = PoseGate()
        assertNotNull(gate.evaluate(v(0f), 1_000L).accepted)
        assertNotNull(gate.evaluate(v(0.04f), 1_033L).accepted)
        assertFalse(gate.evaluate(v(0.08f), 1_066L).rejectedJump)
    }

    @Test
    fun rejectsSingleJumpButConfirmsConsistentFastMotion() {
        val gate = PoseGate()
        gate.evaluate(v(0f), 1_000L)
        val first = gate.evaluate(v(1.0f), 1_033L)
        assertNull(first.accepted)
        assertTrue(first.rejectedJump)
        // Second frame agrees with the new position: this is real fast motion.
        val second = gate.evaluate(v(1.08f), 1_066L)
        assertEquals(v(1.08f), second.accepted)
        assertFalse(second.rejectedJump)
    }

    @Test
    fun alternatingOutliersStayRejected() {
        val gate = PoseGate()
        gate.evaluate(v(0f), 1_000L)
        assertNull(gate.evaluate(v(1.0f), 1_033L).accepted)
        assertNull(gate.evaluate(v(-1.0f), 1_066L).accepted)
        assertNull(gate.evaluate(v(1.2f), 1_099L).accepted)
    }

    @Test
    fun acceptsFreshReacquisitionAfterLongGap() {
        val gate = PoseGate(reacquireResetMs = 700L)
        gate.evaluate(v(0f), 1_000L)
        val fresh = gate.evaluate(v(2.0f), 2_000L)
        assertEquals(v(2.0f), fresh.accepted)
    }
}
