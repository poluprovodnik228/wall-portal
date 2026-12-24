package com.wallportal.facetracker

/**
 * Progressive relaxation of the face search region when landmark tracking
 * misses. The first miss still trusts the predicted area, then the detector
 * widens and finally stops letting the old face position reject candidates.
 */
object ReacquisitionPolicy {
    const val EXPANDED_LOCAL_MISSES = 1
    const val GLOBAL_SEARCH_MISSES = 2

    /** Maximum detector-box distance from the old face, as frame-height fraction. Null means anywhere. */
    fun distanceLimitFraction(consecutiveMisses: Int, hasReference: Boolean): Float? {
        if (!hasReference) return null
        return when {
            consecutiveMisses <= 0 -> 0.20f
            consecutiveMisses == EXPANDED_LOCAL_MISSES -> 0.35f
            else -> null
        }
    }

    fun isGlobalSearch(consecutiveMisses: Int): Boolean =
        consecutiveMisses >= GLOBAL_SEARCH_MISSES

    /** One mesh attempt per validated head; failed body attempts cannot starve the detector. */
    fun shouldTryBodyCrop(consecutiveMisses: Int, captureUs: Long, bodyUs: Long, triedUs: Long, previousWasBody: Boolean): Boolean =
        consecutiveMisses > 0 && !previousWasBody && bodyUs > triedUs &&
            captureUs - bodyUs in 1L..250_000L


    /** Detector cadence: cheap while face landmarks are healthy, fast on misses. */
    fun detectorIntervalMs(consecutiveMisses: Int): Long = when {
        consecutiveMisses <= 0 -> 600L
        consecutiveMisses == 1 -> 120L
        else -> 0L
    }

    /** Use a full-frame detector pass periodically during acquisition. */
    fun shouldScanFullFrame(attempt: Int): Boolean = attempt % 4 == 0

    /** Cycle top, middle and bottom before the next full-frame scan. */
    fun bandIndex(attempt: Int): Int {
        val slot = if (attempt <= 0) 0 else (attempt - 1) % 4
        return if (slot <= 2) slot else 0
    }
}
