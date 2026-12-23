package com.wallportal.facetracker

import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Binary protocol shared with src/android_face_server.rs.
 *
 * Frame: 4-byte magic "WPF1", u8 version, u8 type, u16 payload length, payload.
 * All integers are little-endian.
 */
data class PosePacket(
    val sequence: Int,
    val captureTsUs: Long,
    val sendTsUs: Long,
    val flags: Int,
    val x: Float,
    val y: Float,
    val z: Float,
    val yaw: Float,
    val pitch: Float,
    val roll: Float,
    val inferenceUs: Int,
    val cameraFpsX10: Int,
    val inferenceFpsX10: Int,
) {
    fun faceValid(): Boolean = flags and FLAG_FACE_VALID != 0
    fun calibrated(): Boolean = flags and FLAG_CALIBRATED != 0
    fun bodyValid(): Boolean = flags and FLAG_BODY_VALID != 0

    fun encode(): ByteArray {
        val buf = ByteBuffer.allocate(FRAME_LEN).order(ByteOrder.LITTLE_ENDIAN)
        putHeader(buf, TYPE_POSE, POSE_PAYLOAD_LEN)
        buf.putInt(sequence)
        buf.putLong(captureTsUs)
        buf.putLong(sendTsUs)
        buf.putInt(flags)
        buf.putFloat(x)
        buf.putFloat(y)
        buf.putFloat(z)
        buf.putFloat(yaw)
        buf.putFloat(pitch)
        buf.putFloat(roll)
        buf.putInt(inferenceUs)
        buf.putShort(cameraFpsX10.coerceIn(0, 65535).toShort())
        buf.putShort(inferenceFpsX10.coerceIn(0, 65535).toShort())
        check(buf.position() == FRAME_LEN)
        return buf.array()
    }

    companion object {
        const val MAGIC = "WPF1"
        const val VERSION = 1
        const val HEADER_LEN = 8
        const val POSE_PAYLOAD_LEN = 56
        const val FRAME_LEN = HEADER_LEN + POSE_PAYLOAD_LEN
        const val PING_PAYLOAD_LEN = 12
        const val PONG_PAYLOAD_LEN = 20
        const val PING_FRAME_LEN = HEADER_LEN + PING_PAYLOAD_LEN
        const val PONG_FRAME_LEN = HEADER_LEN + PONG_PAYLOAD_LEN
        const val TYPE_POSE = 1
        const val TYPE_PING = 2
        const val TYPE_PONG = 3
        const val TYPE_DEBUG = 4
        const val TYPE_PREVIEW = 5

        const val FLAG_FACE_VALID = 1 shl 0
        const val FLAG_CALIBRATED = 1 shl 1
        const val FLAG_BODY_VALID = 1 shl 2
        const val FLAG_BODY_HEAD_VALID = 1 shl 3
        const val FLAG_FACE_MEASURED = 1 shl 4
        const val FLAG_POSITION_PREDICTED = 1 shl 5
        const val FLAG_POSITION_HELD = 1 shl 6
        const val DEBUG_FLAG_FACE = 1 shl 0
        const val DEBUG_FLAG_BODY = 1 shl 1
        const val DEBUG_FLAG_HELD = 1 shl 2
        const val DEBUG_FLAG_BODY_HEAD_VALID = 1 shl 3

        private fun putHeader(buf: ByteBuffer, type: Int, payloadLen: Int) {
            buf.put(MAGIC.toByteArray(Charsets.US_ASCII))
            buf.put(VERSION.toByte())
            buf.put(type.toByte())
            buf.putShort(payloadLen.toShort())
        }

        fun encodePing(sequence: Int, clientSendUs: Long): ByteArray {
            val buf = ByteBuffer.allocate(PING_FRAME_LEN).order(ByteOrder.LITTLE_ENDIAN)
            putHeader(buf, TYPE_PING, PING_PAYLOAD_LEN)
            buf.putInt(sequence)
            buf.putLong(clientSendUs)
            check(buf.position() == PING_FRAME_LEN)
            return buf.array()
        }

        /** Face-mesh 2D coordinates for the laptop debug overlay (no video). */
        fun encodeDebug(
            sequence: Int,
            captureTsUs: Long,
            flags: Int,
            points: ByteArray?,
        ): ByteArray {
            val count = ((points?.size ?: 0) / 2).coerceAtMost(478)
            val payloadLen = 20 + count * 2
            val buf = ByteBuffer.allocate(HEADER_LEN + payloadLen).order(ByteOrder.LITTLE_ENDIAN)
            putHeader(buf, TYPE_DEBUG, payloadLen)
            buf.putInt(sequence)
            buf.putLong(captureTsUs)
            buf.putInt(flags)
            buf.putShort(count.toShort())
            buf.putShort(0)
            if (points != null && count > 0) buf.put(points, 0, count * 2)
            check(buf.position() == HEADER_LEN + payloadLen)
            return buf.array()
        }

        /** Small JPEG camera preview for the laptop monitor (not used for tracking). */
        fun encodePreview(
            sequence: Int,
            captureTsUs: Long,
            width: Int,
            height: Int,
            jpeg: ByteArray,
        ): ByteArray {
            val payloadLen = 16 + jpeg.size
            val buf = ByteBuffer.allocate(HEADER_LEN + payloadLen).order(ByteOrder.LITTLE_ENDIAN)
            putHeader(buf, TYPE_PREVIEW, payloadLen)
            buf.putInt(sequence)
            buf.putLong(captureTsUs)
            buf.putShort(width.toShort())
            buf.putShort(height.toShort())
            buf.put(jpeg)
            check(buf.position() == HEADER_LEN + payloadLen)
            return buf.array()
        }

        fun decodePong(frame: ByteArray): Pong? {
            if (frame.size != PONG_FRAME_LEN) return null
            val buf = ByteBuffer.wrap(frame).order(ByteOrder.LITTLE_ENDIAN)
            val magic = ByteArray(4)
            buf.get(magic)
            if (String(magic, Charsets.US_ASCII) != MAGIC) return null
            if (buf.get().toInt() != VERSION) return null
            if (buf.get().toInt() != TYPE_PONG) return null
            if (buf.getShort().toInt() and 0xffff != PONG_PAYLOAD_LEN) return null
            return Pong(
                sequence = buf.int,
                clientSendUs = buf.long,
                serverSendUs = buf.long,
            )
        }
    }
}

data class Pong(val sequence: Int, val clientSendUs: Long, val serverSendUs: Long)
