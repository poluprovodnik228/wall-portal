package com.wallportal.facetracker

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class ReacquisitionPolicyTest {
    @Test
    fun distanceLimitRelaxesThenDisappears() {
        assertEquals(0.20f, ReacquisitionPolicy.distanceLimitFraction(0, true)!!, 0.001f)
        assertEquals(0.35f, ReacquisitionPolicy.distanceLimitFraction(1, true)!!, 0.001f)
        assertNull(ReacquisitionPolicy.distanceLimitFraction(2, true))
        assertNull(ReacquisitionPolicy.distanceLimitFraction(0, false))
        assertFalse(ReacquisitionPolicy.isGlobalSearch(1))
        assertTrue(ReacquisitionPolicy.isGlobalSearch(2))
    }

    @Test
    fun detectorRefreshIsRareWhileLockedAndFastOnMisses() {
        assertTrue(ReacquisitionPolicy.detectorIntervalMs(0) >= 500L)
        assertTrue(ReacquisitionPolicy.detectorIntervalMs(1) < ReacquisitionPolicy.detectorIntervalMs(0))
        assertEquals(0L, ReacquisitionPolicy.detectorIntervalMs(2))
    }

    @Test
    fun validatedBodyCropGetsATurnButCannotStarveFaceSearch() {
        assertTrue(ReacquisitionPolicy.shouldTryBodyCrop(2, 1_100_000, 1_000_000, 0, false))
        assertFalse(ReacquisitionPolicy.shouldTryBodyCrop(0, 1_100_000, 1_000_000, 0, false))
        assertFalse(ReacquisitionPolicy.shouldTryBodyCrop(2, 1_300_000, 1_000_000, 0, false))
        assertFalse(ReacquisitionPolicy.shouldTryBodyCrop(2, 1_100_000, 1_000_000, 1_000_000, false))
        assertFalse(ReacquisitionPolicy.shouldTryBodyCrop(2, 1_100_000, 1_000_000, 0, true))
    }

    @Test
    fun acquisitionCyclesOverlappingTilesThenFullFrame() {
        assertTrue(ReacquisitionPolicy.shouldScanFullFrame(0))
        assertFalse(ReacquisitionPolicy.shouldScanFullFrame(1))
        assertTrue(ReacquisitionPolicy.shouldScanFullFrame(7))
        assertTrue(ReacquisitionPolicy.shouldScanFullFrame(14))
        assertEquals(0, ReacquisitionPolicy.tileColumn(1))
        assertEquals(0, ReacquisitionPolicy.tileRow(1))
        assertEquals(1, ReacquisitionPolicy.tileColumn(2))
        assertEquals(0, ReacquisitionPolicy.tileRow(2))
        assertEquals(0, ReacquisitionPolicy.tileColumn(3))
        assertEquals(1, ReacquisitionPolicy.tileRow(3))
        assertEquals(1, ReacquisitionPolicy.tileColumn(4))
        assertEquals(1, ReacquisitionPolicy.tileRow(4))
        assertEquals(0, ReacquisitionPolicy.tileColumn(5))
        assertEquals(2, ReacquisitionPolicy.tileRow(5))
        assertEquals(1, ReacquisitionPolicy.tileColumn(6))
        assertEquals(2, ReacquisitionPolicy.tileRow(6))
        assertEquals(0, ReacquisitionPolicy.tileColumn(8))
        assertEquals(0, ReacquisitionPolicy.tileRow(8))
    }
}
