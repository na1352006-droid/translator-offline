package com.example.translator

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Rect
import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.AudioTrack
import android.media.MediaRecorder
import com.googlecode.tesseract.android.TessBaseAPI
import com.k2fsa.sherpa.onnx.OfflineModelConfig
import com.k2fsa.sherpa.onnx.OfflineRecognizer
import com.k2fsa.sherpa.onnx.OfflineRecognizerConfig
import com.k2fsa.sherpa.onnx.OfflineTts
import com.k2fsa.sherpa.onnx.OfflineTtsConfig
import com.k2fsa.sherpa.onnx.OfflineTtsModelConfig
import com.k2fsa.sherpa.onnx.OfflineTtsVitsModelConfig
import com.k2fsa.sherpa.onnx.OfflineWhisperModelConfig
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import java.io.File

enum class Lang(val code: String, val label: String, val ocr: String) {
    EN("en", "אנגלית", "eng"),
    HE("he", "עברית", "heb");

    val other get() = if (this == EN) HE else EN
}

/** זיהוי דיבור אופליין (Whisper) */
class SpeechEngine(private val context: Context) {
    private var recognizer: OfflineRecognizer? = null
    private var loaded: Lang? = null
    @Volatile private var recording = false

    fun stop() { recording = false }

    /** מקליט עד לחיצה על עצור, או 28 שניות (המגבלה של Whisper היא 30) */
    @SuppressLint("MissingPermission")
    suspend fun record(): FloatArray = withContext(Dispatchers.IO) {
        val rate = 16000
        val minSize = AudioRecord.getMinBufferSize(
            rate, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT
        )
        val recorder = AudioRecord(
            MediaRecorder.AudioSource.VOICE_RECOGNITION, rate,
            AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT, maxOf(minSize, rate)
        )
        val out = FloatArray(rate * 28)
        var count = 0
        val buffer = ShortArray(1600)
        try {
            recording = true
            recorder.startRecording()
            while (recording && count < out.size) {
                val n = recorder.read(buffer, 0, buffer.size)
                if (n <= 0) break
                var i = 0
                while (i < n && count < out.size) out[count++] = buffer[i++] / 32768f
            }
        } finally {
            recording = false
            recorder.release()
        }
        out.copyOf(count)
    }

    suspend fun transcribe(samples: FloatArray, lang: Lang): String = withContext(Dispatchers.Default) {
        if (loaded != lang) {
            recognizer?.release()
            recognizer = null
            recognizer = OfflineRecognizer(
                assetManager = context.assets,
                config = OfflineRecognizerConfig(
                    modelConfig = OfflineModelConfig(
                        whisper = OfflineWhisperModelConfig(
                            encoder = "whisper/encoder.onnx",
                            decoder = "whisper/decoder.onnx",
                            language = lang.code,
                            task = "transcribe",
                        ),
                        tokens = "whisper/tokens.txt",
                        modelType = "whisper",
                        numThreads = 4,
                    )
                )
            )
            loaded = lang
        }
        val engine = recognizer!!
        val stream = engine.createStream()
        try {
            stream.acceptWaveform(samples, 16000)
            engine.decode(stream)
            engine.getResult(stream).text.trim()
        } finally {
            stream.release()
        }
    }
}

/** הקראה בשתי השפות עם מודלי MMS שארוזים באפליקציה */
class SpeakEngine(private val context: Context) {
    private var voice: OfflineTts? = null
    private var loaded: Lang? = null
    private var track: AudioTrack? = null
    private val lock = Mutex()

    suspend fun speak(text: String, lang: Lang) = lock.withLock {
        stop()
        withContext(Dispatchers.Default) {
            if (loaded != lang) {
                voice?.release()
                voice = null
                loaded = null
                voice = OfflineTts(
                    assetManager = context.assets,
                    config = OfflineTtsConfig(
                        model = OfflineTtsModelConfig(
                            vits = OfflineTtsVitsModelConfig(
                                model = "tts-${lang.code}/model.onnx",
                                tokens = "tts-${lang.code}/tokens.txt",
                            ),
                            numThreads = 2,
                        )
                    )
                )
                loaded = lang
            }
            val audio = voice!!.generate(text = text)
            if (audio.samples.isNotEmpty()) play(audio.samples, audio.sampleRate)
        }
    }

    private fun play(samples: FloatArray, rate: Int) {
        val t = AudioTrack.Builder()
            .setAudioAttributes(
                AudioAttributes.Builder()
                    .setUsage(AudioAttributes.USAGE_MEDIA)
                    .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                    .build()
            )
            .setAudioFormat(
                AudioFormat.Builder()
                    .setEncoding(AudioFormat.ENCODING_PCM_FLOAT)
                    .setSampleRate(rate)
                    .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
                    .build()
            )
            .setTransferMode(AudioTrack.MODE_STATIC)
            .setBufferSizeInBytes(samples.size * 4)
            .build()
        t.write(samples, 0, samples.size, AudioTrack.WRITE_BLOCKING)
        t.play()
        track = t
    }

    fun stop() {
        track?.release()
        track = null
    }
}

data class OcrLine(val text: String, val box: Rect)

/** זיהוי טקסט בתמונה (Tesseract, תומך בעברית) */
class OcrEngine(private val context: Context) {
    private fun prepare(lang: Lang) {
        val dir = File(context.filesDir, "tessdata").apply { mkdirs() }
        val file = File(dir, "${lang.ocr}.traineddata")
        if (file.exists()) return
        val tmp = File(dir, "${lang.ocr}.tmp")
        context.assets.open("tessdata/${file.name}").use { input ->
            tmp.outputStream().use { input.copyTo(it) }
        }
        tmp.renameTo(file)
    }

    suspend fun read(bitmap: Bitmap, lang: Lang): List<OcrLine> = withContext(Dispatchers.Default) {
        prepare(lang)
        val api = TessBaseAPI()
        try {
            check(api.init(context.filesDir.absolutePath, lang.ocr)) { "טעינת מנוע הזיהוי נכשלה" }
            api.setImage(bitmap)
            api.getUTF8Text() // מפעיל את הזיהוי
            val lines = mutableListOf<OcrLine>()
            val level = TessBaseAPI.PageIteratorLevel.RIL_TEXTLINE
            val iterator = api.resultIterator
            if (iterator != null) {
                iterator.begin()
                do {
                    val text = iterator.getUTF8Text(level)?.trim().orEmpty()
                    if (text.length > 1 && iterator.confidence(level) > 40) {
                        lines += OcrLine(text, iterator.getBoundingRect(level))
                    }
                } while (iterator.next(level))
                iterator.delete()
            }
            lines
        } finally {
            api.recycle()
        }
    }
}
