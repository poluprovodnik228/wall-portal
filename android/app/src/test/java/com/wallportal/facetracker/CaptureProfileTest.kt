package com.wallportal.facetracker

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class CaptureProfileTest {
    @Test
    fun exposureIsClampedToSensorRangeAndFrameBudget() {
        val frameNs = 33_333_333L
        assertEquals(4_166_667L, ManualAePolicy.clampExposureNs(4_166_667L, 100_000L, 50_000_000L, frameNs))
        assertEquals(9_500_000L, ManualAePolicy.clampExposureNs(50_000_000L, 100_000L, 50_000_000L, 10_000_000L))
        assertEquals(100_000L, ManualAePolicy.clampExposureNs(1L, 100_000L, 50_000_000L, frameNs))
    }

    @Test
    fun isoMovesGraduallyTowardTargetLuma() {
        val darker = ManualAePolicy.adjustIso(1600, rawLuma = 30f, targetLuma = 78f, 100, 6400)
        assertTrue(darker > 1600)
        assertTrue(darker <= 2000) // capped at 1.25x per update
        val brighter = ManualAePolicy.adjustIso(4000, rawLuma = 150f, targetLuma = 78f, 100, 6400)
        assertTrue(brighter < 4000)
        assertTrue(brighter >= 3200) // capped at 0.8x per update
        assertEquals(100, ManualAePolicy.adjustIso(100, rawLuma = 1f, targetLuma = 78f, 100, 6400))
        assertEquals(5120, ManualAePolicy.adjustIso(6400, rawLuma = 200f, targetLuma = 78f, 100, 6400))
        assertEquals(3000, ManualAePolicy.adjustIso(6000, 78f, 78f, 100, 6400, exposureRatio = 0.5))
        assertEquals(3750, ManualAePolicy.adjustIso(6000, 30f, 78f, 100, 6400, exposureRatio = 0.5))
    }

    @Test
    fun adaptiveExposureShortensForFastMotion() {
        val slow = AdaptiveExposurePolicy.chooseExposureNs(
            faceSpeedPxPerSec = 20f,
            faceSizePx = 100f,
            rawLuma = 80f,
            measuredExposureNs = 8_333_333L,
            currentIso = 1600,
            maxIso = 6400,
            minSensorNs = 100_000L,
            maxSensorNs = 50_000_000L,
            frameDurationNs = 33_333_333L,
        )
        val fast = AdaptiveExposurePolicy.chooseExposureNs(
            faceSpeedPxPerSec = 900f,
            faceSizePx = 100f,
            rawLuma = 80f,
            measuredExposureNs = 8_333_333L,
            currentIso = 1600,
            maxIso = 6400,
            minSensorNs = 100_000L,
            maxSensorNs = 50_000_000L,
            frameDurationNs = 33_333_333L,
        )
        assertTrue(fast < slow)
        assertTrue(fast >= 2_000_000L)
    }

    @Test
    fun highIsoRelaxesShutterWithoutRequiringDarkImage() {
        val noisy = AdaptiveExposurePolicy.chooseExposureNs(
            faceSpeedPxPerSec = 500f,
            faceSizePx = 100f,
            rawLuma = 78f,
            measuredExposureNs = 8_333_333L,
            currentIso = 6068,
            maxIso = 6400,
            minSensorNs = 100_000L,
            maxSensorNs = 50_000_000L,
            frameDurationNs = 33_333_333L,
        )
        val wellLit = AdaptiveExposurePolicy.chooseExposureNs(
            faceSpeedPxPerSec = 500f,
            faceSizePx = 100f,
            rawLuma = 78f,
            measuredExposureNs = 8_333_333L,
            currentIso = 1600,
            maxIso = 6400,
            minSensorNs = 100_000L,
            maxSensorNs = 50_000_000L,
            frameDurationNs = 33_333_333L,
        )
        assertEquals(8_000_000L, wellLit)
        assertTrue(noisy in 12_000_000L..16_000_000L)
    }

    @Test
    fun profileCyclesAndUnknownNameFallsBackToAuto() {
        assertEquals(CaptureProfile.MOTION.next(), CaptureProfile.AUTO)
        assertEquals(CaptureProfile.AUTO, CaptureProfile.fromName("missing"))
        assertEquals(CaptureProfile.AUTO, CaptureProfile.fromName(null))
        assertEquals(CaptureProfile.ADAPTIVE, CaptureProfile.fromName("ADAPTIVE"))
        assertEquals(CaptureProfile.MOTION, CaptureProfile.fromName("MOTION"))
    }
}
