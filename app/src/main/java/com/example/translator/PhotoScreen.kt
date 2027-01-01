package com.example.translator

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.text.TextPaint
import androidx.compose.foundation.Image
import androidx.compose.foundation.layout.*
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.unit.dp
import kotlinx.coroutines.CancellationException

/** מצייר את התרגום מעל כל שורה שזוהתה */
fun drawTranslation(source: Bitmap, lines: List<OcrLine>, translated: List<String>): Bitmap {
    val result = source.copy(Bitmap.Config.ARGB_8888, true)
    val canvas = Canvas(result)
    val background = Paint().apply { color = Color.WHITE; alpha = 235 }
    val text = TextPaint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.BLACK; textAlign = Paint.Align.CENTER }
    lines.zip(translated).forEach { (line, value) ->
        val box = line.box
        canvas.drawRect(box, background)
        text.textSize = box.height() * 0.75f
        val width = text.measureText(value)
        if (width > box.width()) text.textSize *= box.width() / width
        val baseline = box.exactCenterY() - (text.ascent() + text.descent()) / 2
        canvas.drawText(value, box.exactCenterX(), baseline, text)
    }
    return result
}

@Composable
fun PhotoScreen(
    bitmap: Bitmap,
    from: Lang,
    ready: Boolean,
    ocr: OcrEngine,
    translator: TranslateEngine,
    onUse: (String, String) -> Unit,
) {
    var shown by remember(bitmap) { mutableStateOf(bitmap) }
    var source by remember(bitmap) { mutableStateOf("") }
    var result by remember(bitmap) { mutableStateOf("") }
    var status by remember(bitmap) { mutableStateOf("") }

    LaunchedEffect(bitmap, from, ready) {
        shown = bitmap
        source = ""
        result = ""
        if (!ready) { status = "טוען…"; return@LaunchedEffect }
        status = "מזהה טקסט…"
        try {
            val lines = ocr.read(bitmap, from)
            if (lines.isEmpty()) {
                status = "לא זוהה טקסט. בדוק שפת מקור ותאורה"
                return@LaunchedEffect
            }
            status = "מתרגם…"
            val translated = lines.map { translator.translate(it.text, from) }
            shown = drawTranslation(bitmap, lines, translated)
            source = lines.joinToString("\n") { it.text }
            result = translated.joinToString("\n")
            status = ""
        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) {
            status = "שגיאה: ${e.message}"
        }
    }

    Column(Modifier.fillMaxSize(), horizontalAlignment = Alignment.CenterHorizontally) {
        Image(shown.asImageBitmap(), "תמונה", Modifier.weight(1f).fillMaxWidth(), contentScale = ContentScale.Fit)
        if (status.isNotEmpty()) Text(status, Modifier.padding(8.dp))
        if (result.isNotEmpty()) Button(onClick = { onUse(source, result) }) { Text("הצג כטקסט") }
    }
}
