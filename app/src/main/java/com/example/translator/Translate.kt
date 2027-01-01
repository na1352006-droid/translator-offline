package com.example.translator

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.content.res.AssetManager
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import org.json.JSONObject
import java.io.File
import java.io.FileInputStream
import java.nio.FloatBuffer
import java.nio.LongBuffer
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel
import java.text.Normalizer
import kotlin.coroutines.coroutineContext

/** ממפה קובץ לא דחוס ישירות מתוך ה-APK, בלי להעתיק אותו לאחסון */
private fun AssetManager.map(path: String): MappedByteBuffer =
    openFd(path).use { fd ->
        FileInputStream(fd.fileDescriptor).use { stream ->
            stream.channel.map(FileChannel.MapMode.READ_ONLY, fd.startOffset, fd.declaredLength)
        }
    }

/** פירוק טקסט לתת-מילים (SentencePiece unigram, אלגוריתם Viterbi) */
private class Tokenizer(assets: AssetManager, dir: String) {
    private val scores = HashMap<String, Float>()
    private val vocab = HashMap<String, Int>()
    private val words = HashMap<Int, String>()
    private val longest: Int
    val pad: Int
    val eos: Int

    init {
        assets.open("$dir/pieces.tsv").bufferedReader().forEachLine { line ->
            val tab = line.lastIndexOf('\t')
            if (tab > 0) scores[line.substring(0, tab)] = line.substring(tab + 1).toFloat()
        }
        longest = scores.keys.maxOf { it.length }
        val json = JSONObject(assets.open("$dir/vocab.json").bufferedReader().use { it.readText() })
        json.keys().forEach { word ->
            vocab[word] = json.getInt(word)
            words[json.getInt(word)] = word
        }
        val ids = assets.open("$dir/ids.txt").bufferedReader().use { it.readText() }.trim().split(" ").map { it.toInt() }
        pad = ids[0]
        eos = ids[1]
    }

    fun encode(text: String): LongArray {
        val clean = Normalizer.normalize(text, Normalizer.Form.NFKC).trim().split(Regex("\\s+"))
        val s = clean.joinToString("") { "▁$it" }
        val best = DoubleArray(s.length + 1) { Double.NEGATIVE_INFINITY }
        val start = IntArray(s.length + 1)
        best[0] = 0.0
        for (end in 1..s.length) {
            for (begin in maxOf(0, end - longest) until end) {
                val score = scores[s.substring(begin, end)]
                    ?: if (end - begin == 1) -100f else continue // תו לא מוכר
                if (best[begin] + score > best[end]) {
                    best[end] = best[begin] + score
                    start[end] = begin
                }
            }
        }
        val pieces = ArrayList<String>()
        var end = s.length
        while (end > 0) {
            pieces.add(s.substring(start[end], end))
            end = start[end]
        }
        val unknown = vocab.getValue("<unk>")
        return (pieces.asReversed().map { (vocab[it] ?: unknown).toLong() } + eos.toLong()).toLongArray()
    }

    fun decode(ids: List<Long>): String =
        ids.joinToString("") { words[it.toInt()].orEmpty() }
            .replace("<unk>", "")
            .replace('▁', ' ')
            .trim()
}

private class Model(env: OrtEnvironment, assets: AssetManager, dir: String) {
    val tokenizer = Tokenizer(assets, dir)
    val encoder: OrtSession
    val decoder: OrtSession

    init {
        OrtSession.SessionOptions().use { options ->
            options.setIntraOpNumThreads(4)
            encoder = env.createSession(assets.map("$dir/encoder.onnx"), options)
            decoder = env.createSession(assets.map("$dir/decoder.onnx"), options)
        }
    }

    fun close() {
        encoder.close()
        decoder.close()
    }
}

/** תרגום על המכשיר עם מודלי OPUS-MT שארוזים באפליקציה */
class TranslateEngine(private val context: Context) {
    private val env = OrtEnvironment.getEnvironment()
    private val lock = Mutex()
    private var model: Model? = null
    private var loaded: Lang? = null

    /** מוחק את העותקים שגרסה קודמת שמרה באחסון הפנימי */
    suspend fun prepare() = withContext(Dispatchers.IO) {
        File(context.filesDir, "mt-1").deleteRecursively()
        Unit
    }

    /** מתרגם שורה אחר שורה, ובתוך שורה משפט אחר משפט */
    suspend fun translate(text: String, from: Lang): String = lock.withLock {
        withContext(Dispatchers.Default) {
            if (loaded != from) {
                model?.close()
                model = null
                loaded = null
                model = Model(env, context.assets, "mt/${from.code}")
                loaded = from
            }
            val current = model!!
            text.split("\n").map { line ->
                line.split(Regex("(?<=[.!?])\\s+"))
                    .filter { it.isNotBlank() }
                    .map { sentence(current, it) }
                    .joinToString(" ")
            }.joinToString("\n")
        }
    }

    private suspend fun sentence(m: Model, text: String): String {
        val ids = m.tokenizer.encode(text).let { if (it.size > 400) it.copyOf(400) else it }
        val shape = longArrayOf(1, ids.size.toLong())
        val mask = LongArray(ids.size) { 1L }
        OnnxTensor.createTensor(env, LongBuffer.wrap(ids), shape).use { input ->
            OnnxTensor.createTensor(env, LongBuffer.wrap(mask), shape).use { attention ->
                m.encoder.run(mapOf("input_ids" to input, "attention_mask" to attention)).use { encoded ->
                    val hidden = encoded[0] as OnnxTensor
                    val output = arrayListOf(m.tokenizer.pad.toLong())
                    while (output.size <= minOf(200, ids.size * 3 + 10)) {
                        coroutineContext.ensureActive()
                        val next = step(m, output, hidden, attention)
                        if (next == m.tokenizer.eos) break
                        output.add(next.toLong())
                    }
                    return m.tokenizer.decode(output.drop(1))
                }
            }
        }
    }

    private fun step(m: Model, output: List<Long>, hidden: OnnxTensor, attention: OnnxTensor): Int {
        val shape = longArrayOf(1, output.size.toLong())
        OnnxTensor.createTensor(env, LongBuffer.wrap(output.toLongArray()), shape).use { tokens ->
            m.decoder.run(
                mapOf(
                    "input_ids" to tokens,
                    "encoder_hidden_states" to hidden,
                    "encoder_attention_mask" to attention,
                ),
                setOf("logits"),
            ).use { result ->
                val logits: FloatBuffer = (result[0] as OnnxTensor).floatBuffer
                val size = logits.capacity() / output.size
                val offset = (output.size - 1) * size
                var best = 0
                var bestScore = Float.NEGATIVE_INFINITY
                for (i in 0 until size) {
                    val value = logits.get(offset + i)
                    if (i != m.tokenizer.pad && value > bestScore) {
                        best = i
                        bestScore = value
                    }
                }
                return best
            }
        }
    }
}
