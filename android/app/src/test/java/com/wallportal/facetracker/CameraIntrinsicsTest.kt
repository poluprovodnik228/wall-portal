package com.wallportal.facetracker

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Test

class CameraIntrinsicsTest {
    @Test
    fun mapsOnePlusCalibrationToUprightStreamAndRecoversMissingPrincipalPoint() {
        val active = intArrayOf(0, 0, 4096, 3072)
        val crop = intArrayOf(0, 384, 4096, 2688)
        val intrinsics = CameraIntrinsicsMath.fromUprightFrame(
            calibration = floatArrayOf(2705.3569f, 2705.3569f, 0f, 0f, 0f),
            activeArray = active,
            preCorrectionArray = active,
            cropRegion = crop,
            focalLengthMm = 6.06f,
            physicalWidthMm = 9.17504f,
            physicalHeightMm = 6.88128f,
            streamWidth = 1280,
            streamHeight = 720,
            rotationDegrees = 90,
        )
        assertNotNull(intrinsics)
        intrinsics!!
        assertEquals(845.4f, intrinsics.fx, 1f)
        assertEquals(845.4f, intrinsics.fy, 1f)
        assertEquals(360f, intrinsics.cx, 1f)
        assertEquals(640f, intrinsics.cy, 1f)
        assertEquals(720, intrinsics.width)
        assertEquals(1280, intrinsics.height)
    }

    @Test
    fun derivesFocalLengthWhenCalibrationIsMissing() {
        val fromSensor = CameraIntrinsicsMath.fromUprightFrame(
            calibration = null,
            activeArray = intArrayOf(0, 0, 4096, 3072),
            preCorrectionArray = intArrayOf(0, 0, 4096, 3072),
            cropRegion = intArrayOf(0, 384, 4096, 2688),
            focalLengthMm = 6.06f,
            physicalWidthMm = 9.17504f,
            physicalHeightMm = 6.88128f,
            streamWidth = 1280,
            streamHeight = 720,
            rotationDegrees = 90,
        )!!
        assertEquals(845.4f, fromSensor.fx, 1f)
        assertEquals(845.4f, fromSensor.fy, 1f)
        assertEquals(360f, fromSensor.cx, 1f)
        assertEquals(640f, fromSensor.cy, 1f)
    }

    @Test
    fun rotatesCropCoordinatesWithImage() {
        val calibration = floatArrayOf(100f, 100f, 100f, 50f, 0f)
        val active = intArrayOf(0, 0, 200, 100)
        val crop = intArrayOf(20, 10, 180, 90)
        fun make(rotation: Int) = CameraIntrinsicsMath.fromUprightFrame(
            calibration = calibration,
            activeArray = active,
            preCorrectionArray = active,
            cropRegion = crop,
            focalLengthMm = null,
            physicalWidthMm = null,
            physicalHeightMm = null,
            streamWidth = 320,
            streamHeight = 160,
            rotationDegrees = rotation,
        )!!
        val upright = make(0)
        assertEquals(200f, upright.fx, 0.01f)
        assertEquals(200f, upright.fy, 0.01f)
        assertEquals(160f, upright.cx, 0.01f)
        assertEquals(80f, upright.cy, 0.01f)

        val clockwise = make(90)
        assertEquals(80f, clockwise.cx, 0.01f)
        assertEquals(160f, clockwise.cy, 0.01f)
        assertEquals(160, clockwise.width)
        assertEquals(320, clockwise.height)

        val upsideDown = make(180)
        assertEquals(160f, upsideDown.cx, 0.01f)
        assertEquals(80f, upsideDown.cy, 0.01f)

        val counterClockwise = make(270)
        assertEquals(80f, counterClockwise.cx, 0.01f)
        assertEquals(160f, counterClockwise.cy, 0.01f)
        assertEquals(160, counterClockwise.width)
        assertEquals(320, counterClockwise.height)
    }

    @Test
    fun rejectsInvalidCalibrationAndCrop() {
        assertNull(
            CameraIntrinsicsMath.fromUprightFrame(
                calibration = floatArrayOf(0f, 0f, 0f, 0f, 0f),
                activeArray = intArrayOf(0, 0, 4096, 3072),
                preCorrectionArray = null,
                cropRegion = intArrayOf(0, 0, 4096, 3072),
                focalLengthMm = null,
                physicalWidthMm = null,
                physicalHeightMm = null,
                streamWidth = 1280,
                streamHeight = 720,
                rotationDegrees = 90,
            ),
        )
        assertNull(
            CameraIntrinsicsMath.fromUprightFrame(
                calibration = floatArrayOf(100f, 100f, 50f, 50f, 0f),
                activeArray = intArrayOf(0, 0, 200, 100),
                preCorrectionArray = null,
                cropRegion = intArrayOf(150, 0, 250, 100),
                focalLengthMm = null,
                physicalWidthMm = null,
                physicalHeightMm = null,
                streamWidth = 320,
                streamHeight = 160,
                rotationDegrees = 0,
            ),
        )
    }
}
