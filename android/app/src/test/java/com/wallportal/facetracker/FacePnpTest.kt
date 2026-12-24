package com.wallportal.facetracker

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.cos
import kotlin.math.sin

class FacePnpTest {
    private val intrinsics = CameraIntrinsics(
        fx = 1268f, fy = 1268f, cx = 720f, cy = 960f, width = 1440, height = 1920,
    )

    private fun rotation(rollDeg: Float, pitchDeg: Float, yawDeg: Float): Array<DoubleArray> {
        val r = Math.toRadians(rollDeg.toDouble())
        val p = Math.toRadians(pitchDeg.toDouble())
        val y = Math.toRadians(yawDeg.toDouble())
        val rx = arrayOf(
            doubleArrayOf(1.0, 0.0, 0.0),
            doubleArrayOf(0.0, cos(r), -sin(r)),
            doubleArrayOf(0.0, sin(r), cos(r)),
        )
        val ry = arrayOf(
            doubleArrayOf(cos(y), 0.0, sin(y)),
            doubleArrayOf(0.0, 1.0, 0.0),
            doubleArrayOf(-sin(y), 0.0, cos(y)),
        )
        val rz = arrayOf(
            doubleArrayOf(cos(p), -sin(p), 0.0),
            doubleArrayOf(sin(p), cos(p), 0.0),
            doubleArrayOf(0.0, 0.0, 1.0),
        )
        fun mul(a: Array<DoubleArray>, b: Array<DoubleArray>): Array<DoubleArray> =
            Array(3) { i -> DoubleArray(3) { j -> (0..2).sumOf { a[i][it] * b[it][j] } } }
        return mul(rz, mul(rx, ry))
    }

    private fun synthetic(
        rCv: Array<DoubleArray>,
        tCm: DoubleArray,
    ): Pair<FloatArray, FloatArray> {
        val landmarks = FloatArray(478 * 2) { 0.5f }
        for (k in FacePnp.POINT_INDICES.indices) {
            val index = FacePnp.POINT_INDICES[k]
            val px = FacePnp.POINTS_CM[k * 3].toDouble()
            val py = FacePnp.POINTS_CM[k * 3 + 1].toDouble()
            val pz = FacePnp.POINTS_CM[k * 3 + 2].toDouble()
            val qx = rCv[0][0] * px + rCv[0][1] * py + rCv[0][2] * pz + tCm[0]
            val qy = rCv[1][0] * px + rCv[1][1] * py + rCv[1][2] * pz + tCm[1]
            val qz = rCv[2][0] * px + rCv[2][1] * py + rCv[2][2] * pz + tCm[2]
            val u = (intrinsics.fx * qx / qz + intrinsics.cx) / 1440.0
            val v = (intrinsics.fy * qy / qz + intrinsics.cy) / 1920.0
            landmarks[index * 2] = u.toFloat()
            landmarks[index * 2 + 1] = v.toFloat()
        }
        // MediaPipe matrix is column-major; rotation must be S * R_cv (flip Y/Z rows).
        val rMp = Array(3) { row ->
            DoubleArray(3) { col -> if (row == 0) rCv[row][col] else -rCv[row][col] }
        }
        val m = Array(4) { DoubleArray(4) }
        for (row in 0..2) for (col in 0..2) m[row][col] = rMp[row][col]
        m[0][3] = 0.0
        m[1][3] = 0.0
        m[2][3] = -30.0
        m[3][3] = 1.0
        val matrix = FloatArray(16)
        for (row in 0..3) for (col in 0..3) matrix[col * 4 + row] = m[row][col].toFloat()
        return matrix to landmarks
    }

    @Test
    fun estimatesMetricEyePositionIndependentOfVirtualMatrixTranslation() {
        val rCv = rotation(rollDeg = 4f, pitchDeg = -7f, yawDeg = 18f)
        val tCm = doubleArrayOf(4.0, -6.0, 205.0)
        val (matrix, landmarks) = synthetic(rCv, tCm)
        val estimate = FacePnp.estimateEyeCameraMeters(matrix, landmarks, 1440, 1920, intrinsics)
        assertNotNull(estimate)
        estimate!!
        val eyeY = CoordinateCalibration.CANONICAL_EYE_Y_CM.toDouble()
        val eyeZ = CoordinateCalibration.CANONICAL_EYE_Z_CM.toDouble()
        val expectedX = (rCv[0][1] * eyeY + rCv[0][2] * eyeZ + tCm[0]) / 100.0
        val expectedY = (rCv[1][1] * eyeY + rCv[1][2] * eyeZ + tCm[1]) / 100.0
        val expectedZ = (rCv[2][1] * eyeY + rCv[2][2] * eyeZ + tCm[2]) / 100.0
        assertEquals(expectedX.toFloat(), estimate.xMeters, 0.004f)
        assertEquals(expectedY.toFloat(), estimate.yMeters, 0.004f)
        assertEquals(expectedZ.toFloat(), estimate.zMeters, 0.004f)
    }

    @Test
    fun largeYawFacesStillResolveRealisticDistance() {
        val rCv = rotation(rollDeg = -6f, pitchDeg = 10f, yawDeg = -35f)
        val tCm = doubleArrayOf(-12.0, 8.0, 240.0)
        val (matrix, landmarks) = synthetic(rCv, tCm)
        val estimate = FacePnp.estimateEyeCameraMeters(matrix, landmarks, 1440, 1920, intrinsics)
        assertNotNull(estimate)
        assertTrue(estimate!!.zMeters in 1.8f..3.0f)
    }

    @Test
    fun rejectsInvalidInput() {
        val rCv = rotation(0f, 0f, 0f)
        val (matrix, landmarks) = synthetic(rCv, doubleArrayOf(0.0, 0.0, 200.0))
        assertNull(FacePnp.estimateEyeCameraMeters(FloatArray(16), landmarks, 1440, 1920, intrinsics))
        assertNull(FacePnp.estimateEyeCameraMeters(matrix, FloatArray(10), 1440, 1920, intrinsics))
        assertNull(FacePnp.estimateEyeCameraMeters(matrix, landmarks, 0, 1920, intrinsics))
    }

    @Test
    fun smootherBlendsAndResetsAfterGap() {
        val smoother = PoseSmoother(alpha = 0.5f, resetGapMs = 500L)
        val first = smoother.update(Vec3(0f, 0f, 4f), 1000L)
        assertEquals(0f, first.x, 0.0001f)
        val second = smoother.update(Vec3(1f, 2f, 4f), 1060L)
        assertEquals(0.5f, second.x, 0.0001f)
        assertEquals(1f, second.y, 0.0001f)
        val jumped = smoother.update(Vec3(4f, 2f, 4f), 1700L)
        assertEquals(4f, jumped.x, 0.0001f)
        smoother.reset()
        val afterReset = smoother.update(Vec3(-2f, 0f, 4f), 1710L)
        assertEquals(-2f, afterReset.x, 0.0001f)
    }
}
