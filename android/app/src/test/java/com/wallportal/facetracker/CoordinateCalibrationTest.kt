package com.wallportal.facetracker

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class CoordinateCalibrationTest {
    private fun columnMajorTranslation(tx: Float, ty: Float, tz: Float): FloatArray =
        floatArrayOf(
            1f, 0f, 0f, 0f,
            0f, 1f, 0f, 0f,
            0f, 0f, 1f, 0f,
            tx, ty, tz, 1f,
        )

    private fun rowMajorTranslation(tx: Float, ty: Float, tz: Float): FloatArray =
        floatArrayOf(
            1f, 0f, 0f, tx,
            0f, 1f, 0f, ty,
            0f, 0f, 1f, tz,
            0f, 0f, 0f, 1f,
        )

    private fun assertVec(expected: Vec3, actual: Vec3, eps: Float = 1e-4f) {
        assertEquals(expected.x, actual.x, eps)
        assertEquals(expected.y, actual.y, eps)
        assertEquals(expected.z, actual.z, eps)
    }

    @Test
    fun columnMajorMatrixMapsEyesFromCameraToWallCoordinates() {
        val matrix = columnMajorTranslation(0f, 0f, -50f)
        assertFalse(CoordinateCalibration.isRowMajor(matrix))
        val wall = CoordinateCalibration.toWall(matrix, CalibrationConfig(cameraZ = 2f))
        assertVec(Vec3(0f, 0.026246f, 2.465343f), wall)
        // A face nearer the camera is closer to the wall (smaller Z); a face
        // further from the camera (towards the viewer) has larger Z.
        val nearerCamera = CoordinateCalibration.toWall(
            columnMajorTranslation(0f, 0f, -40f),
            CalibrationConfig(cameraZ = 2f),
        )
        val fartherFromCamera = CoordinateCalibration.toWall(
            columnMajorTranslation(0f, 0f, -60f),
            CalibrationConfig(cameraZ = 2f),
        )
        assertTrue(nearerCamera.z < wall.z)
        assertTrue(fartherFromCamera.z > wall.z)
    }

    @Test
    fun rowMajorLayoutIsDetectedAndProducesSamePose() {
        val col = columnMajorTranslation(12f, -4f, -50f)
        val row = rowMajorTranslation(12f, -4f, -50f)
        assertTrue(CoordinateCalibration.isRowMajor(row))
        val cfg = CalibrationConfig(cameraX = 0.1f, cameraY = 0.2f, cameraZ = 2.5f)
        assertVec(CoordinateCalibration.toWall(col, cfg), CoordinateCalibration.toWall(row, cfg))
    }

    @Test
    fun axisSignsOffsetsAndInversionAreExplicit() {
        val matrix = columnMajorTranslation(20f, 10f, -50f)
        val base = CoordinateCalibration.toWall(
            matrix,
            CalibrationConfig(cameraX = 0.5f, cameraY = 0.1f, cameraZ = 2f),
        )
        // Image right -> wall -X, image up -> wall +Y.
        assertEquals(0.3f, base.x, 1e-4f)
        assertEquals(0.1f + 0.01f * (10f + CoordinateCalibration.CANONICAL_EYE_Y_CM), base.y, 1e-4f)

        val inverted = CoordinateCalibration.toWall(
            matrix,
            CalibrationConfig(
                cameraX = 0.5f,
                cameraY = 0.1f,
                cameraZ = 2f,
                invertX = true,
                invertY = true,
                invertZ = true,
                offsetX = 0.02f,
                offsetY = -0.01f,
                offsetZ = 0.03f,
            ),
        )
        assertEquals(0.5f + 0.02f + 0.2f, inverted.x, 1e-4f)
        assertTrue(inverted.y < base.y)
        assertEquals(
            2f + 0.03f + 0.01f * (-50f + CoordinateCalibration.CANONICAL_EYE_Z_CM),
            inverted.z,
            1e-4f,
        )
    }

    @Test
    fun rejectsNonFiniteCalibration() {
        assertTrue(CoordinateCalibration.isFinite(CalibrationConfig()))
        assertFalse(CoordinateCalibration.isFinite(CalibrationConfig(cameraZ = Float.NaN)))
        assertFalse(CoordinateCalibration.isFinite(CalibrationConfig(scale = 2000f)))
    }
}
