package org.hexagonqwen4.hexa;

import android.app.Notification;
import android.app.Service;
import android.content.BroadcastReceiver;
import android.content.Context;
import android.content.Intent;
import android.content.IntentFilter;
import android.content.pm.ServiceInfo;
import android.os.Build;
import android.os.IBinder;
import android.os.PowerManager;
import android.util.Log;

import java.io.File;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.net.HttpURLConnection;
import java.net.URL;

import org.hexagonqwen4.hexa.engine.EngineNotifications;

/**
 * Standalone Foreground Service that embeds Hexagon v79 NPU inference
 * directly inside the Hexa APK process (libhexa_engine.so + assets/libqwen4_skel.so).
 */
public final class EngineService extends Service {

    private static final String TAG = "HexaEngineService";
    private static final int PORT = 8765;

    private static volatile boolean nativeLoaded = false;
    private static volatile boolean serverRunning = false;
    private static volatile boolean serviceRunning = false;
    private static volatile boolean externalDaemon = false;
    private static volatile String lastError = null;

    /** Why the in-app engine couldn't start (null when fine), for the model sheet. */
    public static String getLastError() { return lastError; }
    private BroadcastReceiver screenOffReceiver;

    /** True while this service is alive (so it owns the persistent notification). */
    public static boolean isRunning() { return serviceRunning; }

    /** True while libhexa_engine.so's HTTP server is running inside this app process. */
    public static boolean isEmbeddedServerRunning() { return serverRunning; }

    /** True when a CLI daemon already owned :8765, so the in-app engine stayed out of its way. */
    public static boolean isExternalDaemonDetected() { return externalDaemon; }
    private static final Object WAKE_LOCK_SYNC = new Object();
    private static PowerManager.WakeLock busyWakeLock = null;
    private Thread serverThread;

    public static void setBusyWakeLock(Context ctx, boolean active) {
        synchronized (WAKE_LOCK_SYNC) {
            try {
                if (active) {
                    if (busyWakeLock == null && ctx != null) {
                        PowerManager pm = ctx.getApplicationContext().getSystemService(PowerManager.class);
                        if (pm != null) {
                            busyWakeLock = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "Hexa:Inference");
                            busyWakeLock.setReferenceCounted(false);
                        }
                    }
                    if (busyWakeLock != null) busyWakeLock.acquire(10L * 60L * 1000L);
                } else if (busyWakeLock != null && busyWakeLock.isHeld()) {
                    busyWakeLock.release();
                }
            } catch (Throwable ignored) {
            }
        }
    }

    private static native int startServerNative(int port, String modelDir, String skelDir, String stateDir);
    private static native void stopServerNative();

    @Override
    public void onCreate() {
        super.onCreate();
        serviceRunning = true;
        EngineNotifications.ensureChannel(this);
        Notification notif = EngineNotifications.initial(this);
        if (Build.VERSION.SDK_INT >= 34) {
            startForeground(EngineNotifications.NOTIF_ID, notif, ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC);
        } else {
            startForeground(EngineNotifications.NOTIF_ID, notif);
        }
        screenOffReceiver = new BroadcastReceiver() {
            @Override public void onReceive(Context context, Intent intent) {
                HexaApp.get(context).getEngine().onScreenOff();
            }
        };
        registerReceiver(screenOffReceiver, new IntentFilter(Intent.ACTION_SCREEN_OFF), Context.RECEIVER_NOT_EXPORTED);
        startEmbeddedEngineIfNeeded();
        HexaApp.get(this).getEngine().pollNow();
    }

    @Override
    public int onStartCommand(Intent intent, int flags, int startId) {
        startEmbeddedEngineIfNeeded();
        String action = intent != null ? intent.getAction() : null;
        if (EngineNotifications.ACTION_KILL.equals(action)) {
            HexaApp.get(this).getEngine().killAsync();
        } else if (EngineNotifications.ACTION_START.equals(action)) {
            HexaApp.get(this).getEngine().startAsync(null);
        }
        return START_STICKY;
    }

    /** Android 15+ caps dataSync foreground time; stop cleanly instead of being killed. */
    @Override
    public void onTimeout(int startId, int fgsType) {
        Log.w(TAG, "dataSync foreground time limit reached; stopping service");
        stopSelf();
    }

    @Override
    public void onDestroy() {
        serviceRunning = false;
        if (screenOffReceiver != null) {
            try { unregisterReceiver(screenOffReceiver); } catch (Throwable ignored) {}
            screenOffReceiver = null;
        }
        super.onDestroy();
        if (nativeLoaded && serverRunning) {
            try {
                stopServerNative();
            } catch (Throwable ignored) {
            }
            serverRunning = false;
        }
    }

    @Override
    public IBinder onBind(Intent intent) {
        return null;
    }

    private synchronized void startEmbeddedEngineIfNeeded() {
        if (serverRunning || (serverThread != null && serverThread.isAlive())) return;

        serverThread = new Thread(() -> {
            // If an external CLI daemon is already serving 127.0.0.1:8765, stay out of its way.
            if (isPortAlive()) {
                Log.i(TAG, "Port " + PORT + " already active, reusing existing daemon.");
                externalDaemon = true;
                return;
            }
            externalDaemon = false;

            File filesDir = getFilesDir();
            File stateDir = new File(filesDir, "states");
            if (!stateDir.exists()) stateDir.mkdirs();

            String skelDir = extractSkelTo(filesDir);
            String modelDir = resolveModelDir();
            Log.i(TAG, "Starting standalone Hexagon engine: modelDir=" + modelDir + " skelDir=" + skelDir);

            try {
                if (!nativeLoaded) {
                    System.loadLibrary("hexa_engine");
                    nativeLoaded = true;
                }
                serverRunning = true;
                lastError = null;
                int rc = startServerNative(PORT, modelDir, skelDir, stateDir.getAbsolutePath());
                Log.i(TAG, "Embedded server exited with rc=" + rc);
                if (rc != 0) {
                    lastError = "The engine exited (code " + rc + "). Check the model files in " + modelDir + ".";
                }
            } catch (Throwable t) {
                Log.e(TAG, "Failed to start embedded engine", t);
                lastError = (t instanceof UnsatisfiedLinkError)
                    ? "This build doesn't include the engine library (libhexa_engine.so)."
                    : ("The engine stopped: " + t.getClass().getSimpleName());
            } finally {
                serverRunning = false;
            }
        }, "HexaEngine");
        serverThread.start();
    }

    private String extractSkelTo(File dir) {
        File out = new File(dir, "libqwen4_skel.so");
        File tmp = new File(dir, "libqwen4_skel.so.tmp");
        try (InputStream is = getAssets().open("libqwen4_skel.so")) {
            byte[] data = is.readAllBytes();
            try (FileOutputStream fos = new FileOutputStream(tmp)) {
                fos.write(data);
            }
            tmp.setReadable(true, false);
            if (!tmp.renameTo(out)) {
                try (FileOutputStream fos = new FileOutputStream(out)) {
                    fos.write(data);
                }
                tmp.delete();
            }
            out.setReadable(true, false);
            return dir.getAbsolutePath();
        } catch (Exception e) {
            Log.w(TAG, "Could not extract libqwen4_skel.so from assets, falling back", e);
            return "/data/local/tmp";
        }
    }

    private String resolveModelDir() {
        File[] candidates = new File[]{
            new File(getFilesDir(), "qwen4"),
            new File("/data/local/tmp/qwen4"),
            getExternalFilesDir("qwen4")
        };
        for (File dir : candidates) {
            if (dir != null && new File(dir, "qwen4_tok.bin").canRead()) {
                return dir.getAbsolutePath();
            }
        }
        File ext = getExternalFilesDir("qwen4");
        return (ext != null) ? ext.getAbsolutePath() : "/data/local/tmp/qwen4";
    }

    private static boolean isPortAlive() {
        HttpURLConnection conn = null;
        try {
            conn = (HttpURLConnection) new URL("http://127.0.0.1:" + PORT + "/health").openConnection();
            conn.setConnectTimeout(400);
            conn.setReadTimeout(400);
            return conn.getResponseCode() == 200;
        } catch (Exception e) {
            return false;
        } finally {
            if (conn != null) conn.disconnect();
        }
    }
}
