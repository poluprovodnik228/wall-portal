package com.wallportal.facetracker

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class LatestValueTest {
    @Test
    fun overwritesUnconsumedValueInsteadOfQueuing() {
        val slot = LatestValue<Int>()
        assertFalse(slot.set(1))
        assertTrue(slot.set(2))
        assertTrue(slot.set(3))
        assertEquals(3, slot.take(0))
        assertNull(slot.take(0))
    }

    @Test
    fun takeWithTimeoutReturnsNullWhenEmpty() {
        val slot = LatestValue<String>()
        assertNull(slot.take(10))
        slot.set("x")
        assertEquals("x", slot.take(10))
        slot.set("y")
        slot.clear()
        assertNull(slot.take(0))
    }
}
