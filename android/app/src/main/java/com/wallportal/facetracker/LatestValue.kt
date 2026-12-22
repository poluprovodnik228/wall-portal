package com.wallportal.facetracker

/** Single latest-value slot. There is no queue and no replay of old poses. */
class LatestValue<T> {
    private val lock = Object()
    private var value: T? = null
    private var occupied = false

    /** Stores [next], replacing an unconsumed previous value. Returns true if replaced. */
    fun set(next: T): Boolean = synchronized(lock) {
        val replaced = occupied
        value = next
        occupied = true
        lock.notifyAll()
        replaced
    }

    fun take(timeoutMs: Long = 100): T? {
        synchronized(lock) {
            if (!occupied && timeoutMs > 0) {
                lock.wait(timeoutMs)
            }
            if (!occupied) return null
            val out = value
            value = null
            occupied = false
            @Suppress("UNCHECKED_CAST")
            return out as T?
        }
    }

    /** Stores [next] and returns the previous unconsumed value, if any. */
    fun swap(next: T): T? = synchronized(lock) {
        val old = if (occupied) value else null
        value = next
        occupied = true
        lock.notifyAll()
        old
    }

    fun clear() = synchronized(lock) {
        value = null
        occupied = false
    }
}
