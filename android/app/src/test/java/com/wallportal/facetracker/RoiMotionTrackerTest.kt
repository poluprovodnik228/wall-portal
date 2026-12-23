package com.wallportal.facetracker

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class RoiMotionTrackerTest {
    @Test
    fun predictsConstantMotionUsingCaptureTimestamps() {
        val tracker = RoiMotionTracker(velocityBlend = 1f)
        tracker.update(100f, 200f, 80f, 1_000_000L)
        tracker.update(133f, 200f, 80f, 1_033_000L)
        val predicted = tracker.predict(1_066_000L)
        assertNotNull(predicted)
        predicted!!
        assertEquals(166f, predicted.centerX, 0.5f)
        assertEquals(200f, predicted.centerY, 0.5f)
    }

    @Test
    fun capsPredictionHorizon() {
        val tracker = RoiMotionTracker(velocityBlend = 1f, maxPredictionSec = 0.1f)
        tracker.update(100f, 100f, 80f, 1_000_000L)
        tracker.update(140f, 100f, 80f, 1_040_000L) // 1000 px/s
        val predicted = tracker.predict(2_000_000L)!!
        assertEquals(240f, predicted.centerX, 0.5f)
    }

    @Test
    fun resetsVelocityAfterLongGap() {
        val tracker = RoiMotionTracker(velocityBlend = 1f)
        tracker.update(100f, 100f, 80f, 1_000_000L)
        tracker.update(140f, 100f, 80f, 1_040_000L)
        tracker.update(200f, 200f, 80f, 2_000_000L)
        val predicted = tracker.predict(2_050_000L)!!
        assertEquals(200f, predicted.centerX, 0.01f)
        assertEquals(200f, predicted.centerY, 0.01f)
    }

    @Test
    fun resetClearsState() {
        val tracker = RoiMotionTracker()
        tracker.update(10f, 20f, 30f, 1_000_000L)
        assertTrue(tracker.hasState())
        tracker.reset()
        assertFalse(tracker.hasState())
        assertNull(tracker.predict(1_010_000L))
    }
}
