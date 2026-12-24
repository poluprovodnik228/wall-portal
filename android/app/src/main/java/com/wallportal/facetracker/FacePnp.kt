package com.wallportal.facetracker

import kotlin.math.abs
import kotlin.math.hypot

/**
 * Metric eye position from MediaPipe face landmarks and real camera intrinsics.
 *
 * The MediaPipe facial transformation matrix's rotation is stable across frames
 * but its translation is expressed in a crop-dependent virtual camera and
 * jitters when the crop changes. We keep the rotation, convert it to the
 * OpenCV camera convention (x right, y down, z forward) and solve the camera
 * translation by linear least squares over canonical 3D face-model points.
 * The canonical eye point then follows in real centimetres, independent of the
 * face crop size or position.
 */
object FacePnp {
    data class CameraPoint(val xMeters: Float, val yMeters: Float, val zMeters: Float)

    internal val POINT_INDICES = intArrayOf(0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100, 105, 110, 115, 120, 125, 130, 135, 140, 145, 150, 155, 160, 165, 170, 175, 180, 185, 190, 195, 200, 205, 210, 215, 220, 225, 230, 235, 240, 245, 250, 255, 260, 265, 270, 275, 280, 285, 290, 295, 300, 305, 310, 315, 320, 325, 330, 335, 340, 345, 350, 355, 360, 365, 370, 375, 380, 385, 390, 395, 400, 405, 410, 415, 420, 425, 430, 435, 440, 445, 450, 455, 460, 465)

    internal val POINTS_CM = floatArrayOf(
        0.0000f, -3.4064f, 5.9795f, 0.0000f, 0.3657f, 7.2429f, 0.0000f, 8.2618f, 4.4815f,
        0.0000f, -4.7456f, 5.5295f, -0.4161f, -1.4664f, 6.4477f, -4.4658f, 2.4230f, 3.1552f,
        -4.1610f, 3.0591f, 3.7196f, -5.7998f, 2.3495f, 2.2041f, -1.9149f, -3.8031f, 5.0289f,
        -0.4964f, -0.4757f, 7.4404f, -4.7655f, -0.7016f, 3.5346f, -1.2209f, 4.1422f, 5.1060f,
        -0.7298f, -1.5937f, 5.8332f, -2.6445f, 4.5247f, 4.9216f, -5.7210f, 4.2546f, 2.8309f,
        -1.0436f, -1.4650f, 5.6625f, -1.4691f, -4.0364f, 4.6049f, -0.6697f, -4.9498f, 5.5096f,
        -1.7291f, -4.6187f, 4.8545f, -1.8266f, -4.3995f, 4.3990f, -2.3423f, 0.5722f, 4.2943f,
        -3.9866f, 5.1095f, 4.4663f, -4.1958f, 2.2352f, 3.3751f, -1.3058f, -0.6728f, 6.4160f,
        -2.4302f, 1.1315f, 4.0390f, -0.2426f, -1.4629f, 7.0715f, -4.6710f, 2.6645f, 3.0841f,
        -5.0006f, -6.1351f, 1.8925f, -2.4129f, -8.2589f, 4.1192f, -3.1772f, 2.2943f, 3.7757f,
        -4.0689f, -7.9931f, 1.9251f, -1.9983f, 2.4965f, 3.6891f, -3.6701f, 2.9277f, 3.7243f,
        -1.7762f, -2.6839f, 5.2131f, -3.3118f, -7.6608f, 3.3830f, 0.0000f, -8.7652f, 4.8914f,
        -1.2558f, -4.7879f, 5.2371f, -2.2853f, -4.0512f, 4.5824f, -1.7800f, 2.8600f, 3.8816f,
        0.0000f, 1.0594f, 6.7746f, 0.0000f, -6.9915f, 5.1535f, -3.8329f, -1.5373f, 4.1377f,
        -3.8784f, -6.0418f, 3.3111f, -6.5832f, -3.9413f, 0.0703f, -0.9230f, -0.5290f, 7.0034f,
        -4.6229f, 3.4747f, 3.6463f, -3.2698f, 1.4707f, 3.7319f, -1.3970f, -1.3401f, 5.6304f,
        -1.2364f, -1.5856f, 5.4805f, -1.0314f, 2.3827f, 4.6158f, 0.4161f, -1.4664f, 6.4477f,
        4.4658f, 2.4230f, 3.1552f, 4.1610f, 3.0591f, 3.7196f, 5.7998f, 2.3495f, 2.2041f,
        1.9149f, -3.8031f, 5.0289f, 0.4964f, -0.4757f, 7.4404f, 4.7655f, -0.7016f, 3.5346f,
        1.2209f, 4.1422f, 5.1060f, 0.7298f, -1.5937f, 5.8332f, 2.6445f, 4.5247f, 4.9216f,
        5.7210f, 4.2546f, 2.8309f, 1.0436f, -1.4650f, 5.6625f, 1.4691f, -4.0364f, 4.6049f,
        0.6697f, -4.9498f, 5.5096f, 1.7291f, -4.6187f, 4.8545f, 1.9296f, -4.4118f, 4.4971f,
        3.3273f, 0.1049f, 4.1139f, 2.1697f, -5.4404f, 4.4559f, 5.7333f, 1.4117f, 2.4317f,
        6.4652f, 0.9371f, 1.6899f, 1.8207f, 1.4680f, 4.2241f, 1.6113f, 0.3393f, 4.8954f,
        1.3340f, -0.2838f, 6.0970f, 5.0853f, -7.1786f, 0.7147f, 0.1799f, -1.6899f, 6.5733f,
        2.1961f, -4.5983f, 4.4798f, 2.7240f, 2.3158f, 3.7772f, 2.7240f, 2.9618f, 3.8718f,
        4.0184f, 2.4837f, 3.4409f, 3.3118f, -7.6608f, 3.3830f, 2.3090f, -8.9742f, 3.6091f,
        1.3251f, -5.1065f, 5.2050f, 2.8502f, -3.6657f, 4.4850f, 1.8451f, -4.0989f, 4.2473f,
        1.2468f, 0.2303f, 5.6810f, 3.8329f, -1.5373f, 4.1377f, 3.8784f, -6.0418f, 3.3111f,
        6.5832f, -3.9413f, 0.0703f, 0.9230f, -0.5290f, 7.0034f, 4.6229f, 3.4747f, 3.6463f,
        3.2698f, 1.4707f, 3.7319f, 1.3970f, -1.3401f, 5.6304f, 1.2364f, -1.5856f, 5.4805f,
        1.0314f, 2.3827f, 4.6158f,
    )

    private const val EYE_Y_CM = CoordinateCalibration.CANONICAL_EYE_Y_CM.toDouble()
    private const val EYE_Z_CM = CoordinateCalibration.CANONICAL_EYE_Z_CM.toDouble()

    fun estimateEyeCameraMeters(
        faceMatrix: FloatArray,
        landmarksFull: FloatArray,
        frameWidth: Int,
        frameHeight: Int,
        intrinsics: CameraIntrinsics,
    ): CameraPoint? {
        if (faceMatrix.size != 16 || frameWidth <= 0 || frameHeight <= 0) return null
        if (intrinsics.width <= 0 || intrinsics.height <= 0) return null
        if (landmarksFull.size < 468 * 2) return null
        val rowMajor = rowMajorMatrix(faceMatrix) ?: return null
        if (!rowMajor.all { it.isFinite() }) return null

        val sx = frameWidth.toDouble() / intrinsics.width
        val sy = frameHeight.toDouble() / intrinsics.height
        if (!sx.isFinite() || !sy.isFinite() || sx <= 0.0 || sy <= 0.0) return null
        val fx = intrinsics.fx.toDouble() * sx
        val fy = intrinsics.fy.toDouble() * sy
        val cx = intrinsics.cx.toDouble() * sx
        val cy = intrinsics.cy.toDouble() * sy
        if (!fx.isFinite() || !fy.isFinite() || fx <= 1.0 || fy <= 1.0) return null

        // MediaPipe rotation -> OpenCV camera rotation: flip camera Y and Z.
        val r00 = rowMajor[0].toDouble()
        val r01 = rowMajor[1].toDouble()
        val r02 = rowMajor[2].toDouble()
        val r10 = -rowMajor[4].toDouble()
        val r11 = -rowMajor[5].toDouble()
        val r12 = -rowMajor[6].toDouble()
        val r20 = -rowMajor[8].toDouble()
        val r21 = -rowMajor[9].toDouble()
        val r22 = -rowMajor[10].toDouble()

        var n = 0
        var sumRx = 0.0
        var sumRy = 0.0
        var sumRx2Ry2 = 0.0
        var b0 = 0.0
        var b1 = 0.0
        var b2 = 0.0
        val pointCount = POINT_INDICES.size
        for (k in 0 until pointCount) {
            val idx = POINT_INDICES[k]
            val lx = landmarksFull[idx * 2].toDouble()
            val ly = landmarksFull[idx * 2 + 1].toDouble()
            if (!lx.isFinite() || !ly.isFinite()) continue
            if (abs(lx) > 2.0 || abs(ly) > 2.0) continue
            val px = POINTS_CM[k * 3].toDouble()
            val py = POINTS_CM[k * 3 + 1].toDouble()
            val pz = POINTS_CM[k * 3 + 2].toDouble()
            val qx = r00 * px + r01 * py + r02 * pz
            val qy = r10 * px + r11 * py + r12 * pz
            val qz = r20 * px + r21 * py + r22 * pz
            val rx = (lx * frameWidth - cx) / fx
            val ry = (ly * frameHeight - cy) / fy
            val rhs1 = rx * qz - qx
            val rhs2 = ry * qz - qy
            n += 1
            sumRx += rx
            sumRy += ry
            sumRx2Ry2 += rx * rx + ry * ry
            b0 += rhs1
            b1 += rhs2
            b2 -= rx * rhs1 + ry * rhs2
        }
        if (n < 24) return null

        // Normal equations for translation T; Tx and Ty are eliminated first.
        val a02 = -sumRx
        val a12 = -sumRy
        val denom = sumRx2Ry2 - (a02 * a02 + a12 * a12) / n
        if (!denom.isFinite() || abs(denom) < 1e-9) return null
        val tz = (b2 - (a02 * b0 + a12 * b1) / n) / denom
        val tx = (b0 - a02 * tz) / n
        val ty = (b1 - a12 * tz) / n
        if (!tz.isFinite() || !tx.isFinite() || !ty.isFinite()) return null
        if (tz !in 20.0..1500.0) return null

        val ex = (r01 * EYE_Y_CM + r02 * EYE_Z_CM + tx) / 100.0
        val ey = (r11 * EYE_Y_CM + r12 * EYE_Z_CM + ty) / 100.0
        val ez = (r21 * EYE_Y_CM + r22 * EYE_Z_CM + tz) / 100.0
        if (!ex.isFinite() || !ey.isFinite() || !ez.isFinite()) return null
        if (ez !in 0.15..12.0 || abs(ex) > 8.0 || abs(ey) > 8.0) return null
        return CameraPoint(ex.toFloat(), ey.toFloat(), ez.toFloat())
    }

    private fun rowMajorMatrix(matrix: FloatArray): FloatArray? {
        val rowMag = hypot(hypot(matrix[3].toDouble(), matrix[7].toDouble()), matrix[11].toDouble())
        val colMag = hypot(hypot(matrix[12].toDouble(), matrix[13].toDouble()), matrix[14].toDouble())
        val isRowMajor = rowMag > 1.0 && rowMag > colMag * 2.0
        return if (isRowMajor) {
            matrix.copyOf()
        } else {
            FloatArray(16) { i ->
                val row = i / 4
                val col = i % 4
                matrix[col * 4 + row]
            }
        }
    }
}
