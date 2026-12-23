package com.wallportal.facetracker

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class TrackingDiagnosticsTest {
    @Test
    fun recordsReasonsAndResetClearsWindow() {
        val counters = TrackingCounters()
        counters.recordFreshFace()
        counters.recordHeldFace()
        counters.recordBodyPose(headValid = true)
        counters.recordBodyPose(headValid = false)
        counters.record(TrackingLossReason.DETECTION_REJECTED_BY_DISTANCE)
        counters.record(TrackingLossReason.LANDMARKER_EMPTY)
        counters.record(TrackingLossReason.LANDMARKER_EMPTY)

        val summary = counters.summary()
        assertTrue(summary.contains("fresh=1"))
        assertTrue(summary.contains("held=1"))
        assertTrue(summary.contains("body=2/1"))
        assertTrue(summary.contains("DETECTION_REJECTED_BY_DISTANCE=1"))
        assertTrue(summary.contains("LANDMARKER_EMPTY=2"))
        assertEquals(2, counters.count(TrackingLossReason.LANDMARKER_EMPTY))

        counters.reset()
        assertEquals(0, counters.freshFace)
        assertEquals(0, counters.count(TrackingLossReason.LANDMARKER_EMPTY))
        assertTrue(counters.summary().startsWith("fresh=0 held=0 body=0/0"))
    }
}
