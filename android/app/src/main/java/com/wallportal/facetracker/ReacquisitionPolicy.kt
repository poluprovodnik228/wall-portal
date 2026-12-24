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

    /** Six overlapping squares plus one full-frame pass per global search cycle. */
    const val SEARCH_COLUMNS = 2
    const val SEARCH_ROWS = 3
    const val SEARCH_TILES = SEARCH_COLUMNS * SEARCH_ROWS

    /** Use a full-frame detector pass periodically during acquisition. */
    fun shouldScanFullFrame(attempt: Int): Boolean =
        attempt <= 0 || attempt % (SEARCH_TILES + 1) == 0

    /** Order tiles row by row: upper, middle, lower, then repeat. */
    fun tileIndex(attempt: Int): Int {
        if (attempt <= 0) return 0
        return ((attempt - 1) % (SEARCH_TILES + 1)).coerceAtMost(SEARCH_TILES - 1)
    }

    fun tileColumn(attempt: Int): Int = tileIndex(attempt) % SEARCH_COLUMNS

    fun tileRow(attempt: Int): Int = tileIndex(attempt) / SEARCH_COLUMNS
}
