package com.wallportal.facetracker

import kotlin.math.abs
import kotlin.math.hypot

data class Vec3(val x: Float, val y: Float, val z: Float)

/**
 * First-version controlled calibration: the phone is mounted parallel to the
 * wall, opposite the user. Coordinates are portal metres (X right, Y up,
 * Z towards the viewer), camera position is its offset from the portal centre.
 */
data class CalibrationConfig(
    val cameraX: Float = 0f,
    val cameraY: Float = 0f,
    val cameraZ: Float = 2f,
    val offsetX: Float = 0f,
    val offsetY: Float = 0f,
    val offsetZ: Float = 0f,
    val scale: Float = 0.01f,
    val invertX: Boolean = false,
    val invertY: Boolean = false,
    val invertZ: Boolean = false,
)

object CoordinateCalibration {
    // Midpoint of eye corner landmarks 33, 133, 362, 263 in MediaPipe's
    // canonical_face_model.obj (centimetres, +Y up, +Z towards the face front).
    const val CANONICAL_EYE_Y_CM = 2.6246f
    const val CANONICAL_EYE_Z_CM = 3.4657f

    /**
     * Applies a MediaPipe facial transformation matrix to a canonical point.
     * MediaPipe returns a column-major 4x4 array, but we auto-detect row-major
     * matrices too so a vendor/version layout change does not silently map the
     * translation to zero.
     */
    fun transformPoint(matrix: FloatArray, pointCm: Vec3): Vec3 {
        require(matrix.size == 16) { "face matrix must have 16 elements" }
        val rowMajor = if (isRowMajor(matrix)) {
            matrix
        } else {
            FloatArray(16) { i ->
                val row = i / 4
                val col = i % 4
                matrix[col * 4 + row]
            }
        }
        val x = rowMajor[0] * pointCm.x + rowMajor[1] * pointCm.y +
            rowMajor[2] * pointCm.z + rowMajor[3]
        val y = rowMajor[4] * pointCm.x + rowMajor[5] * pointCm.y +
            rowMajor[6] * pointCm.z + rowMajor[7]
        val z = rowMajor[8] * pointCm.x + rowMajor[9] * pointCm.y +
            rowMajor[10] * pointCm.z + rowMajor[11]
        return Vec3(x, y, z)
    }

    /**
     * True when the translation lives in indices 3/7/11 (row-major) rather
     * than 12/13/14 (column-major). Translation magnitude is tens of cm for a
     * face in front of the camera, while the opposite layout's slots are the
     * near-zero perspective row.
     */
    fun isRowMajor(matrix: FloatArray): Boolean {
        val rowMag = hypot(hypot(matrix[3].toDouble(), matrix[7].toDouble()), matrix[11].toDouble())
        val colMag = hypot(hypot(matrix[12].toDouble(), matrix[13].toDouble()), matrix[14].toDouble())
        return rowMag > 1.0 && rowMag > colMag * 2.0
    }

    fun wallFromCameraPoint(cam: Vec3, config: CalibrationConfig): Vec3 {
        // Camera looks from the wall into the room (+Z wall): image right is
        // wall -X, image up is wall +Y, camera +Z (backwards) is wall -Z.
        val signX = if (config.invertX) 1f else -1f
        val signY = if (config.invertY) -1f else 1f
        val signZ = if (config.invertZ) 1f else -1f
        return Vec3(
            config.cameraX + config.offsetX + config.scale * signX * cam.x,
            config.cameraY + config.offsetY + config.scale * signY * cam.y,
            config.cameraZ + config.offsetZ + config.scale * signZ * cam.z,
        )
    }

    fun toWall(faceMatrix: FloatArray, config: CalibrationConfig): Vec3 =
        wallFromCameraPoint(
            transformPoint(
                faceMatrix,
                Vec3(0f, CANONICAL_EYE_Y_CM, CANONICAL_EYE_Z_CM),
            ),
            config,
        )

    fun measureFace(observation: FaceObservation, config: CalibrationConfig): Vec3? {
        if (!observation.faceFound || observation.landmarks == null || observation.landmarks.isEmpty()) return null
        val matrix = observation.matrix ?: return null
        val zoom = observation.poseScale.takeIf { it.isFinite() && it > 0f } ?: 1f
        return toWall(matrix, config.copy(scale = config.scale * zoom))
    }

    /**
     * Calibrated metric pose from the full-frame landmarks and the upright
     * camera intrinsics. Independent of the face crop size, unlike the
     * matrix+poseScale path kept for replay compatibility.
     */
    fun measureFacePnp(
        observation: FaceObservation,
        config: CalibrationConfig,
        intrinsics: CameraIntrinsics?,
    ): Vec3? {
        if (!observation.faceFound || observation.landmarks == null || observation.landmarks.isEmpty()) return null
        val matrix = observation.matrix ?: return null
        val points = observation.faceLandmarksFull ?: return null
        val intr = intrinsics ?: return null
        if (observation.frameWidth <= 0 || observation.frameHeight <= 0) return null
        val eye = FacePnp.estimateEyeCameraMeters(
            matrix, points, observation.frameWidth, observation.frameHeight, intr,
        ) ?: return null
        // OpenCV camera (x right, y down, z forward) -> the MediaPipe-like
        // axes expected by wallFromCameraPoint (x right, y up, z to camera).
        val camCm = Vec3(eye.xMeters * 100f, -eye.yMeters * 100f, -eye.zMeters * 100f)
        return wallFromCameraPoint(camCm, config)
    }

    fun inWallBounds(pose: Vec3): Boolean =
        pose.x.isFinite() && pose.y.isFinite() && pose.z.isFinite() &&
            pose.x in -5f..5f && pose.y in -5f..5f && pose.z in 0.35f..10f

    fun isFinite(config: CalibrationConfig): Boolean =
        listOf(
            config.cameraX, config.cameraY, config.cameraZ,
            config.offsetX, config.offsetY, config.offsetZ, config.scale,
        ).all { it.isFinite() && abs(it) < 1000f }
}

/** Light EMA smoothing before the jump gate; resets after a tracking gap. */
class PoseSmoother(
    private val alpha: Float = 0.6f,
    private val resetGapMs: Long = 500L,
) {
    private var last: Vec3? = null
    private var lastAtMs = 0L

    fun reset() {
        last = null
        lastAtMs = 0L
    }

    fun update(pose: Vec3, nowMs: Long): Vec3 {
        val previous = last
        val gap = nowMs - lastAtMs
        val out = if (previous == null || gap !in 1L..resetGapMs) {
            pose
        } else {
            Vec3(
                previous.x + (pose.x - previous.x) * alpha,
                previous.y + (pose.y - previous.y) * alpha,
                previous.z + (pose.z - previous.z) * alpha,
            )
        }
        last = out
        lastAtMs = nowMs
        return out
    }
}
