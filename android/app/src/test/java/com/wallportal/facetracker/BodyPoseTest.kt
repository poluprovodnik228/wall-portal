package com.wallportal.facetracker

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class BodyPoseTest {
    @Test
    fun confidentPointRequiresFiniteInFrameAndConfidence() {
        val good = BodyPoint(0.5f, 0.4f, -0.2f, visibility = 0.9f, presence = 0.8f)
        assertTrue(good.confident)
        assertFalse(good.copy(visibility = 0.2f).confident)
        assertFalse(good.copy(visibility = null, presence = null).confident)
        assertTrue(good.copy(visibility = null, presence = 0.9f).confident)
        assertFalse(good.copy(x = 1.2f).confident)
        assertFalse(good.copy(y = Float.NaN).confident)
    }
}
