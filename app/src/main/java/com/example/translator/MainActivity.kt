package com.example.translator

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.ImageDecoder
import android.net.Uri
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.BackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.*
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalClipboardManager
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalLayoutDirection
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.style.TextDirection
import androidx.compose.ui.unit.LayoutDirection
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.content.ContextCompat
import androidx.core.content.FileProvider
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject
import java.io.File

val Blue = Color(0xFF1A73E8)
val Surface2 = Color(0xFFF1F3F4)
val BlueLight = Color(0xFFD3E3FD)

class MainActivity : ComponentActivity() {
    private lateinit var translator: TranslateEngine
    private lateinit var speech: SpeechEngine
    private lateinit var speaker: SpeakEngine
    private lateinit var ocr: OcrEngine

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        translator = TranslateEngine(applicationContext)
        speech = SpeechEngine(applicationContext)
        speaker = SpeakEngine(applicationContext)
        ocr = OcrEngine(applicationContext)
        setContent {
            CompositionLocalProvider(LocalLayoutDirection provides LayoutDirection.Rtl) {
                MaterialTheme(colorScheme = lightColorScheme(primary = Blue, surface = Color.White, background = Color.White)) {
                    Surface(Modifier.fillMaxSize()) {
                        App(translator, speech, speaker, ocr)
                    }
                }
            }
        }
    }

    override fun onStop() {
        super.onStop()
        speech.stop()
        speaker.stop()
    }

    override fun onDestroy() {
        speaker.stop()
        super.onDestroy()
    }
}

data class Entry(val from: Lang, val source: String, val result: String)

class History(context: Context) {
    private val prefs = context.getSharedPreferences("history", Context.MODE_PRIVATE)

    fun load(): List<Entry> {
        val array = JSONArray(prefs.getString("items", "[]"))
        return (0 until array.length()).map {
            val o = array.getJSONObject(it)
            Entry(Lang.valueOf(o.getString("from")), o.getString("source"), o.getString("result"))
        }
    }

    fun save(items: List<Entry>) {
        val array = JSONArray()
        items.forEach {
            array.put(JSONObject().put("from", it.from.name).put("source", it.source).put("result", it.result))
        }
        prefs.edit().putString("items", array.toString()).apply()
    }
}

fun loadBitmap(context: Context, uri: Uri): Bitmap =
    ImageDecoder.decodeBitmap(ImageDecoder.createSource(context.contentResolver, uri)) { decoder, info, _ ->
        decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
        val longest = maxOf(info.size.width, info.size.height)
        if (longest > 2000) {
            decoder.setTargetSize(info.size.width * 2000 / longest, info.size.height * 2000 / longest)
        }
    }.copy(Bitmap.Config.ARGB_8888, false)

val contentText = TextStyle(textDirection = TextDirection.Content)

@Composable
fun App(translator: TranslateEngine, speech: SpeechEngine, speaker: SpeakEngine, ocr: OcrEngine) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    val clipboard = LocalClipboardManager.current
    val snackbar = remember { SnackbarHostState() }
    val history = remember { History(context.applicationContext) }

    var from by rememberSaveable { mutableStateOf(Lang.EN) }
    var input by rememberSaveable { mutableStateOf("") }
    var output by remember { mutableStateOf("") }
    var ready by remember { mutableStateOf<Boolean?>(null) }
    var recording by remember { mutableStateOf(false) }
    var busy by remember { mutableStateOf<String?>(null) }
    var screen by rememberSaveable { mutableStateOf("main") }
    var photo by remember { mutableStateOf<Bitmap?>(null) }
    var entries by remember { mutableStateOf(history.load()) }

    fun message(text: String) { scope.launch { snackbar.showSnackbar(text) } }

    fun addHistory(source: String, result: String) {
        if (source.isBlank() || result.isBlank()) return
        entries = (listOf(Entry(from, source, result)) + entries.filter { it.source != source }).take(100)
        history.save(entries)
    }

    LaunchedEffect(Unit) {
        ready = try {
            translator.prepare()
            true
        } catch (e: Exception) {
            message("הכנת המודלים נכשלה, בדוק שיש מקום פנוי במכשיר")
            false
        }
    }

    // תרגום אוטומטי תוך כדי הקלדה
    LaunchedEffect(input, from, ready) {
        if (input.isBlank() || ready != true) { output = ""; return@LaunchedEffect }
        delay(350)
        try {
            output = translator.translate(input, from)
            delay(1500)
            addHistory(input, output)
        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) {
            message("שגיאת תרגום: ${e.message}")
        }
    }

    fun startRecording() {
        recording = true
        speaker.stop()
        scope.launch {
            try {
                val samples = speech.record()
                recording = false
                if (samples.size < 8000) return@launch
                busy = "מזהה דיבור…"
                val text = speech.transcribe(samples, from)
                if (text.isBlank()) message("לא זוהה דיבור") else input = text
            } catch (e: Exception) {
                message("שגיאה בזיהוי הדיבור: ${e.message}")
            } finally {
                recording = false
                busy = null
            }
        }
    }

    val micPermission = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) {
        if (it) startRecording() else message("צריך הרשאת מיקרופון")
    }

    fun mic() {
        if (recording) speech.stop()
        else if (busy == null) {
            val granted = ContextCompat.checkSelfPermission(context, Manifest.permission.RECORD_AUDIO)
            if (granted == PackageManager.PERMISSION_GRANTED) startRecording()
            else micPermission.launch(Manifest.permission.RECORD_AUDIO)
        }
    }

    fun openImage(uri: Uri) {
        scope.launch {
            try {
                photo = withContext(Dispatchers.IO) { loadBitmap(context, uri) }
                screen = "photo"
            } catch (e: Exception) {
                message("לא הצלחתי לפתוח את התמונה")
            }
        }
    }

    val photoUri = remember {
        FileProvider.getUriForFile(context, "${context.packageName}.files", File(context.cacheDir, "photo.jpg"))
    }
    val camera = rememberLauncherForActivityResult(ActivityResultContracts.TakePicture()) { if (it) openImage(photoUri) }
    val gallery = rememberLauncherForActivityResult(ActivityResultContracts.PickVisualMedia()) { it?.let(::openImage) }

    fun speak(text: String, lang: Lang) {
        if (text.isBlank()) return
        scope.launch {
            try {
                speaker.speak(text, lang)
            } catch (e: Exception) {
                message("שגיאה בהקראה: ${e.message}")
            }
        }
    }

    BackHandler(screen != "main") { screen = "main" }

    Scaffold(snackbarHost = { SnackbarHost(snackbar) }) { padding ->
        Column(Modifier.fillMaxSize().padding(padding).imePadding().padding(horizontal = 12.dp)) {
            // כותרת
            Row(Modifier.fillMaxWidth().height(56.dp), verticalAlignment = Alignment.CenterVertically) {
                if (screen != "main") {
                    IconButton(onClick = { screen = "main" }) { Icon(Icons.Default.Close, "סגור") }
                }
                Text("מתרגם", Modifier.weight(1f).padding(horizontal = 8.dp), fontSize = 22.sp)
                if (screen == "main") {
                    IconButton(onClick = { screen = "history" }) { Icon(Icons.Default.History, "היסטוריה") }
                }
            }

            if (ready == null) {
                Text("טוען…")
                LinearProgressIndicator(Modifier.fillMaxWidth().padding(vertical = 8.dp))
            }

            when (screen) {
                "history" -> {
                    TextButton(onClick = { entries = emptyList(); history.save(entries) }) { Text("ניקוי היסטוריה") }
                    LazyColumn(Modifier.weight(1f)) {
                        items(entries) { e ->
                            Column(Modifier.fillMaxWidth().clickable { from = e.from; input = e.source; screen = "main" }.padding(12.dp)) {
                                Text(e.source, Modifier.fillMaxWidth(), style = contentText)
                                Text(e.result, Modifier.fillMaxWidth(), color = Color.Gray, style = contentText)
                            }
                            HorizontalDivider()
                        }
                    }
                }

                "photo" -> {
                    photo?.let { bitmap ->
                        Box(Modifier.weight(1f)) {
                            PhotoScreen(bitmap, from, ready == true, ocr, translator) { source, result ->
                                input = source
                                output = result
                                screen = "main"
                            }
                        }
                    }
                    LanguageBar(from) { from = from.other }
                }

                else -> {
                    Column(Modifier.weight(1f).verticalScroll(rememberScrollState())) {
                        // טקסט מקור
                        Card(Modifier.fillMaxWidth(), shape = RoundedCornerShape(24.dp), colors = CardDefaults.cardColors(containerColor = Surface2)) {
                            Column(Modifier.padding(16.dp)) {
                                BasicTextField(
                                    value = input,
                                    onValueChange = { input = it },
                                    modifier = Modifier.fillMaxWidth().heightIn(min = 130.dp),
                                    textStyle = contentText.copy(fontSize = 24.sp),
                                    decorationBox = { field ->
                                        if (input.isEmpty()) Text("הקלד טקסט", fontSize = 24.sp, color = Color.Gray)
                                        field()
                                    }
                                )
                                Row {
                                    IconButton(onClick = { speak(input, from) }) { Icon(Icons.Default.VolumeUp, "הקראה") }
                                    IconButton(onClick = { clipboard.getText()?.let { input = it.text } }) { Icon(Icons.Default.ContentPaste, "הדבקה") }
                                    Spacer(Modifier.weight(1f))
                                    IconButton(onClick = { input = "" }) { Icon(Icons.Default.Clear, "ניקוי") }
                                }
                            }
                        }
                        // תרגום
                        if (output.isNotBlank()) {
                            Spacer(Modifier.height(10.dp))
                            Card(Modifier.fillMaxWidth(), shape = RoundedCornerShape(24.dp), colors = CardDefaults.cardColors(containerColor = BlueLight)) {
                                Column(Modifier.padding(16.dp)) {
                                    Text(output, Modifier.fillMaxWidth(), style = contentText.copy(fontSize = 24.sp))
                                    Row {
                                        IconButton(onClick = { speak(output, from.other) }) { Icon(Icons.Default.VolumeUp, "הקראה") }
                                        IconButton(onClick = { clipboard.setText(AnnotatedString(output)) }) { Icon(Icons.Default.ContentCopy, "העתקה") }
                                    }
                                }
                            }
                        }
                    }

                    busy?.let {
                        LinearProgressIndicator(Modifier.fillMaxWidth())
                        Text(it)
                    }
                    LanguageBar(from) {
                        from = from.other
                        if (output.isNotBlank()) input = output
                    }
                    // כפתורים תחתונים
                    Row(Modifier.fillMaxWidth().padding(vertical = 12.dp), horizontalArrangement = Arrangement.SpaceEvenly, verticalAlignment = Alignment.CenterVertically) {
                        FilledTonalIconButton(onClick = { gallery.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)) }, modifier = Modifier.size(60.dp)) {
                            Icon(Icons.Default.Image, "תמונה מהגלריה")
                        }
                        FilledIconButton(
                            onClick = { mic() },
                            modifier = Modifier.size(84.dp),
                            shape = CircleShape,
                            colors = IconButtonDefaults.filledIconButtonColors(containerColor = if (recording) Color(0xFFD93025) else Blue)
                        ) {
                            Icon(if (recording) Icons.Default.Stop else Icons.Default.Mic, "דיבור", Modifier.size(38.dp))
                        }
                        FilledTonalIconButton(onClick = { camera.launch(photoUri) }, modifier = Modifier.size(60.dp)) {
                            Icon(Icons.Default.PhotoCamera, "מצלמה")
                        }
                    }
                }
            }
        }
    }
}

@Composable
fun LanguageBar(from: Lang, onSwap: () -> Unit) {
    Row(Modifier.fillMaxWidth().padding(vertical = 6.dp), verticalAlignment = Alignment.CenterVertically) {
        LanguageChip(from.label, Modifier.weight(1f), onSwap)
        IconButton(onClick = onSwap) { Icon(Icons.Default.SwapHoriz, "החלפת שפות") }
        LanguageChip(from.other.label, Modifier.weight(1f), onSwap)
    }
}

@Composable
fun LanguageChip(label: String, modifier: Modifier, onClick: () -> Unit) {
    FilledTonalButton(onClick = onClick, modifier = modifier.height(48.dp), shape = RoundedCornerShape(14.dp)) {
        Text(label, fontSize = 16.sp)
    }
}
