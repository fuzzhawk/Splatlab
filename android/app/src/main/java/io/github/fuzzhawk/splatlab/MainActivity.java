package io.github.fuzzhawk.splatlab;

import android.Manifest;
import android.annotation.SuppressLint;
import android.app.Activity;
import android.content.ActivityNotFoundException;
import android.content.ContentValues;
import android.content.Intent;
import android.content.pm.ApplicationInfo;
import android.content.pm.PackageManager;
import android.graphics.Insets;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.os.Environment;
import android.provider.MediaStore;
import android.util.Base64;
import android.view.View;
import android.view.WindowInsets;
import android.view.WindowInsetsController;
import android.view.WindowManager;
import android.webkit.JavascriptInterface;
import android.webkit.PermissionRequest;
import android.webkit.RenderProcessGoneDetail;
import android.webkit.ValueCallback;
import android.webkit.WebChromeClient;
import android.webkit.WebResourceRequest;
import android.webkit.WebResourceResponse;
import android.webkit.WebSettings;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import android.widget.FrameLayout;
import android.widget.Toast;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.util.Collections;
import java.util.HashMap;
import java.util.Map;

/** Shows the bundled web app and gives it the things a browser normally provides: camera, file picker, saving, screen lock. */
public class MainActivity extends Activity {
    // Reserved by Google for apps that serve their own files; https makes the camera and WebGPU available.
    private static final String HOST = "appassets.androidplatform.net";
    private static final int CAMERA = 1, FILES = 2;
    private FrameLayout root;
    private WebView web;
    private PermissionRequest waiting;
    private ValueCallback<Uri[]> picker;

    @Override protected void onCreate(Bundle state) {
        super.onCreate(state);
        root = new FrameLayout(this);
        setContentView(root);
        root.setOnApplyWindowInsetsListener((v, w) -> { // keep clear of the status bar, gesture bar, notch and keyboard
            int l, t, r, b;
            if (Build.VERSION.SDK_INT >= 30) {
                Insets i = w.getInsets(WindowInsets.Type.systemBars() | WindowInsets.Type.displayCutout() | WindowInsets.Type.ime());
                l = i.left; t = i.top; r = i.right; b = i.bottom;
            } else {
                l = w.getSystemWindowInsetLeft(); t = w.getSystemWindowInsetTop(); r = w.getSystemWindowInsetRight(); b = w.getSystemWindowInsetBottom();
            }
            v.setPadding(l, t, r, b);
            return Build.VERSION.SDK_INT >= 30 ? WindowInsets.CONSUMED : w.consumeSystemWindowInsets();
        });
        boolean night = (getResources().getConfiguration().uiMode & 0x30) == 0x20;
        root.setBackgroundColor(getColor(R.color.bg));
        if (Build.VERSION.SDK_INT >= 30) {
            int light = WindowInsetsController.APPEARANCE_LIGHT_STATUS_BARS | WindowInsetsController.APPEARANCE_LIGHT_NAVIGATION_BARS;
            getWindow().getInsetsController().setSystemBarsAppearance(night ? 0 : light, light);
        }
        if (Build.VERSION.SDK_INT >= 33) getOnBackInvokedDispatcher().registerOnBackInvokedCallback(0, this::back);
        open();
    }

    @SuppressLint("SetJavaScriptEnabled")
    private void open() {
        web = new WebView(this);
        root.removeAllViews();
        root.addView(web, new FrameLayout.LayoutParams(-1, -1));
        web.setBackgroundColor(getColor(R.color.bg));
        web.setOverScrollMode(View.OVER_SCROLL_NEVER);
        WebSettings s = web.getSettings();
        s.setJavaScriptEnabled(true);
        s.setDomStorageEnabled(true);
        s.setMediaPlaybackRequiresUserGesture(false);
        s.setTextZoom(100);
        s.setAllowFileAccess(false);
        s.setAllowContentAccess(false);
        WebView.setWebContentsDebuggingEnabled((getApplicationInfo().flags & ApplicationInfo.FLAG_DEBUGGABLE) != 0);
        web.addJavascriptInterface(new Bridge(), "SplatlabAndroid");
        web.setWebViewClient(new Client());
        web.setWebChromeClient(new Chrome());
        web.loadUrl("https://" + HOST + "/index.html");
    }

    private final class Client extends WebViewClient {
        @Override public WebResourceResponse shouldInterceptRequest(WebView v, WebResourceRequest q) {
            Uri u = q.getUrl();
            if (!HOST.equals(u.getHost())) return null;
            String p = u.getPath() == null || u.getPath().equals("/") ? "/index.html" : u.getPath();
            Map<String, String> h = new HashMap<>(Collections.singletonMap("Cache-Control", "no-cache"));
            try {
                InputStream in = getAssets().open("www" + p);
                return new WebResourceResponse(mime(p), null, 200, "OK", h, in);
            } catch (IOException e) {
                return new WebResourceResponse("text/plain", "utf-8", 404, "Not Found", h, null);
            }
        }

        @Override public boolean shouldOverrideUrlLoading(WebView v, WebResourceRequest q) {
            if (HOST.equals(q.getUrl().getHost())) return false;
            try { startActivity(new Intent(Intent.ACTION_VIEW, q.getUrl())); } catch (ActivityNotFoundException e) { say("No browser found."); }
            return true;
        }

        @Override public boolean onRenderProcessGone(WebView v, RenderProcessGoneDetail d) { // out of memory: reopen, the project is saved
            v.destroy();
            open();
            say("Splatlab ran out of memory and restarted. Try a lower quality setting.");
            return true;
        }
    }

    private static String mime(String p) {
        String e = p.substring(p.lastIndexOf('.') + 1);
        switch (e) {
            case "html": return "text/html";
            case "js": return "text/javascript";
            case "css": return "text/css";
            case "wasm": return "application/wasm";
            case "svg": return "image/svg+xml";
            case "png": return "image/png";
            case "woff2": return "font/woff2";
            case "webmanifest": return "application/manifest+json";
            default: return "application/octet-stream";
        }
    }

    private final class Chrome extends WebChromeClient {
        @Override public void onPermissionRequest(PermissionRequest r) {
            boolean video = HOST.equals(r.getOrigin().getHost());
            for (String x : r.getResources()) video &= x.equals(PermissionRequest.RESOURCE_VIDEO_CAPTURE);
            if (!video) { r.deny(); return; }
            if (checkSelfPermission(Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) { r.grant(r.getResources()); return; }
            waiting = r;
            requestPermissions(new String[] {Manifest.permission.CAMERA}, CAMERA);
        }

        @Override public boolean onShowFileChooser(WebView v, ValueCallback<Uri[]> cb, FileChooserParams p) {
            if (picker != null) picker.onReceiveValue(null);
            picker = cb;
            String a = String.join(",", p.getAcceptTypes()); // Android has no type for .ply, .splat or .bvh, so show every file for those
            Intent i = new Intent(Intent.ACTION_GET_CONTENT).addCategory(Intent.CATEGORY_OPENABLE).setType(a.startsWith("image/") || a.startsWith("video/") ? a : "*/*");
            i.putExtra(Intent.EXTRA_ALLOW_MULTIPLE, p.getMode() == FileChooserParams.MODE_OPEN_MULTIPLE);
            try { startActivityForResult(i, FILES); } catch (ActivityNotFoundException e) { picker = null; cb.onReceiveValue(null); say("No file picker found."); }
            return true;
        }
    }

    @Override public void onRequestPermissionsResult(int code, String[] names, int[] ok) {
        if (code != CAMERA || waiting == null) return;
        if (ok.length > 0 && ok[0] == PackageManager.PERMISSION_GRANTED) waiting.grant(waiting.getResources()); else waiting.deny();
        waiting = null;
    }

    @Override protected void onActivityResult(int code, int result, Intent d) {
        if (code != FILES || picker == null) return;
        Uri[] u = null;
        if (result == RESULT_OK && d != null) {
            if (d.getClipData() != null) { u = new Uri[d.getClipData().getItemCount()]; for (int i = 0; i < u.length; i++) u[i] = d.getClipData().getItemAt(i).getUri(); }
            else if (d.getData() != null) u = new Uri[] {d.getData()};
        }
        picker.onReceiveValue(u);
        picker = null;
    }

    /** Back closes a dialog or the camera first, then leaves the app without ending a running job. */
    private void back() { web.evaluateJavascript("globalThis.splatlabBack?.() === true", r -> { if (!"true".equals(r)) moveTaskToBack(true); }); }
    @Override public void onBackPressed() { back(); }
    private void say(String m) { runOnUiThread(() -> Toast.makeText(this, m, Toast.LENGTH_LONG).show()); }

    /** Called from src/app/android.js. Only our bundled page is ever loaded in this view, so nothing else can reach it. */
    private final class Bridge {
        private Uri uri;
        private OutputStream out;

        @JavascriptInterface public synchronized boolean saveStart(String name, String type) {
            try {
                saveCancel();
                ContentValues v = new ContentValues();
                v.put(MediaStore.Downloads.DISPLAY_NAME, name);
                v.put(MediaStore.Downloads.MIME_TYPE, type);
                v.put(MediaStore.Downloads.RELATIVE_PATH, Environment.DIRECTORY_DOWNLOADS + "/Splatlab");
                v.put(MediaStore.Downloads.IS_PENDING, 1);
                uri = getContentResolver().insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, v);
                out = uri == null ? null : getContentResolver().openOutputStream(uri);
                return out != null;
            } catch (IOException | RuntimeException e) { saveCancel(); return false; }
        }

        @JavascriptInterface public synchronized boolean saveChunk(String b64) {
            try { out.write(Base64.decode(b64, Base64.DEFAULT)); return true; } catch (IOException | RuntimeException e) { saveCancel(); return false; }
        }

        @JavascriptInterface public synchronized boolean saveEnd() {
            try {
                out.close();
                ContentValues v = new ContentValues();
                v.put(MediaStore.Downloads.IS_PENDING, 0);
                getContentResolver().update(uri, v, null, null);
                out = null; uri = null;
                return true;
            } catch (IOException | RuntimeException e) { saveCancel(); return false; }
        }

        private void saveCancel() {
            try { if (out != null) out.close(); } catch (IOException ignored) { }
            try { if (uri != null) getContentResolver().delete(uri, null, null); } catch (RuntimeException ignored) { }
            out = null; uri = null;
        }

        @JavascriptInterface public void keepAwake(boolean on) {
            runOnUiThread(() -> { if (on) getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON); else getWindow().clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON); });
        }
    }
}
