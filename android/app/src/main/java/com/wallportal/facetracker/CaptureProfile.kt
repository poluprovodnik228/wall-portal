package com.wallportal.facetracker

import kotlin.math.roundToInt

/**
 * Camera exposure priority presets. A shorter sensor exposure reduces motion
 * blur while tracking; ISO is adjusted from the measured raw luma when manual
 * sensor control is available.
 */
enum class CaptureProfile(
    val label: String,
    val exposureNs: Long?,
    val adaptive: Boolean = false,
) {
    AUTO("авто", null),
    ADAPTIVE("адапт.", null, adaptive = true),
    LOW_LIGHT("1/60", 16_666_667L),
    BALANCED("1/120", 8_333_333L),
    MOTION("1/240", 4_166_667L);

    val usesManualControl: Boolean get() = exposureNs != null || adaptive

    fun next(): CaptureProfile = entries[(ordinal + 1) % entries.size]

    companion object {
        fun fromName(name: String?): CaptureProfile =
            entries.firstOrNull { it.name == name } ?: AUTO
    }
}

object ManualAePolicy {
    const val TARGET_LUMA = 110f

    fun clampExposureNs(
        targetNs: Long,
        minNs: Long,
        maxNs: Long,
        frameDurationNs: Long,
    ): Long {
        val safeMin = minNs.coerceAtLeast(1L)
        val safeMax = maxNs.coerceAtLeast(safeMin)
        val frameCap = (frameDurationNs * 95L / 100L).coerceAtLeast(safeMin)
        return targetNs.coerceIn(safeMin, minOf(safeMax, frameCap))
    }

    fun adjustIso(
        currentIso: Int,
        rawLuma: Float,
        targetLuma: Float,
        minIso: Int,
        maxIso: Int,
        exposureRatio: Double = 1.0,
    ): Int {
        if (!rawLuma.isFinite() || rawLuma <= 1f || minIso <= 0) return currentIso
        val safeMax = maxIso.coerceAtLeast(minIso)
        val scale = (targetLuma / rawLuma).coerceIn(0.80f, 1.25f)
        return (currentIso * scale * exposureRatio).roundToInt().coerceIn(minIso, safeMax)
    }

    fun initialIso(profile: CaptureProfile, minIso: Int, maxIso: Int): Int {
        val preferred = when (profile) {
            CaptureProfile.AUTO -> 1600
            CaptureProfile.ADAPTIVE -> 1600
            CaptureProfile.LOW_LIGHT -> 1600
            CaptureProfile.BALANCED -> 3200
            CaptureProfile.MOTION -> 5000
        }
        return preferred.coerceIn(minIso.coerceAtLeast(100), maxIso.coerceAtLeast(minIso.coerceAtLeast(100)))
    }
}
