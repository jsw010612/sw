package com.divradar.app;

import android.app.AlarmManager;
import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.os.SystemClock;
import android.appwidget.AppWidgetManager;
import android.appwidget.AppWidgetProvider;
import android.content.ComponentName;
import android.content.Context;
import android.content.Intent;
import android.net.Uri;
import android.widget.RemoteViews;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.BufferedReader;
import java.io.InputStreamReader;
import java.net.HttpURLConnection;
import java.net.URL;
import java.net.URLEncoder;
import java.nio.charset.StandardCharsets;
import java.text.DecimalFormat;

/**
 * 홈 화면 작은 위젯: 자동매매 서버의 잔고·손익·보유 요약
 * 서버가 ntfy 주제 "<NTFY_TOPIC>-status" 에 올린 마지막 상태(JSON)를 HTTPS 로 가져옴 (알림은 안 울림)
 */
public class TradeWidget extends AppWidgetProvider {

    static final String ACT_REFRESH = "com.divradar.app.TRADE_REFRESH";
    static final String ACT_REPOST = "com.divradar.app.TRADE_REPOST";
    private static final int[] HOLD = {R.id.th1, R.id.th2, R.id.th3};
    private static final DecimalFormat WON = new DecimalFormat("#,##0");

    @Override
    public void onUpdate(Context ctx, AppWidgetManager mgr, int[] ids) {
        schedule(ctx);
        work(ctx);
    }

    /** 다음 갱신 예약 — 화면이 꺼져 있어도(절전 모드 포함) 깨워서 실행. 장중(평일 9~16시) 20분, 그 외 60분 */
    static void schedule(Context ctx) {
        Context app = ctx.getApplicationContext();
        Intent r = new Intent(app, TradeWidget.class);
        r.setAction(ACT_REFRESH);
        PendingIntent pi = PendingIntent.getBroadcast(app, 202, r, PendingIntent.FLAG_UPDATE_CURRENT | PendingIntent.FLAG_IMMUTABLE);
        AlarmManager am = (AlarmManager) app.getSystemService(Context.ALARM_SERVICE);
        if (am == null) return;
        java.util.Calendar c = java.util.Calendar.getInstance(java.util.TimeZone.getTimeZone("Asia/Seoul"));
        int dow = c.get(java.util.Calendar.DAY_OF_WEEK), h = c.get(java.util.Calendar.HOUR_OF_DAY);
        boolean market = dow != java.util.Calendar.SATURDAY && dow != java.util.Calendar.SUNDAY && h >= 9 && h < 16;
        long gap = (market ? 20 : 60) * 60000L;
        am.cancel(pi);                         // 예전 방식(반복 알람)이 남아 있으면 지움
        am.setAndAllowWhileIdle(AlarmManager.ELAPSED_REALTIME_WAKEUP, SystemClock.elapsedRealtime() + gap, pi);
    }

    @Override
    public void onReceive(Context ctx, Intent intent) {
        super.onReceive(ctx, intent);
        String a = intent.getAction();
        if (ACT_REFRESH.equals(a)) {
            schedule(ctx);                     // 먼저 다음 차례를 예약 (이번 갱신이 실패해도 끊기지 않게)
            work(ctx);
        }
        else if (ACT_REPOST.equals(a)) {
            // 사용자가 밀어서 지웠을 때 바로 다시 띄움 (네트워크 없이 마지막 상태로)
            Context app = ctx.getApplicationContext();
            notifyLock(app, RadarWidget.prefs(app).getString("trade", null));
        } else if (Intent.ACTION_BOOT_COMPLETED.equals(a) || Intent.ACTION_MY_PACKAGE_REPLACED.equals(a)) {
            schedule(ctx);
            work(ctx);
        }
    }

    private void work(Context ctx) {
        final PendingResult pr = goAsync();
        final Context app = ctx.getApplicationContext();
        render(app, RadarWidget.prefs(app).getString("trade", null));
        new Thread(() -> {
            try {
                fetch(app);
            } finally {
                pr.finish();
            }
        }).start();
    }

    static void refreshAsync(Context ctx) {
        final Context app = ctx.getApplicationContext();
        new Thread(() -> fetch(app)).start();
    }

    static void fetch(Context ctx) {
        String topic = RadarWidget.prefs(ctx).getString("topic", "");
        String latest = null;
        if (!topic.isEmpty()) {
            HttpURLConnection c = null;
            try {
                String t = URLEncoder.encode(topic + "-status", "UTF-8");
                c = (HttpURLConnection) new URL("https://ntfy.sh/" + t + "/json?poll=1&since=12h").openConnection();
                c.setConnectTimeout(10000);
                c.setReadTimeout(15000);
                c.setRequestProperty("User-Agent", "DivRadar-Android");
                if (c.getResponseCode() == 200) {
                    BufferedReader br = new BufferedReader(new InputStreamReader(c.getInputStream(), StandardCharsets.UTF_8));
                    String line;
                    while ((line = br.readLine()) != null) {
                        try {
                            JSONObject m = new JSONObject(line);
                            if ("message".equals(m.optString("event"))) {
                                String body = m.optString("message", "");
                                new JSONObject(body);          // 상태 JSON 인지 확인
                                latest = body;                 // 마지막(가장 최근) 것으로 덮어씀
                            }
                        } catch (Exception ignored) {
                        }
                    }
                }
            } catch (Exception ignored) {
            } finally {
                if (c != null) c.disconnect();
            }
            if (latest != null) RadarWidget.prefs(ctx).edit().putString("trade", latest).apply();
        }
        render(ctx, latest != null ? latest : RadarWidget.prefs(ctx).getString("trade", null));
    }

    private static String won(double v, boolean sign) {
        String s = WON.format(Math.abs(v));
        return (v < 0 ? "-" : (sign && v > 0 ? "+" : "")) + s;
    }

    static void render(Context ctx, String json) {
        notifyLock(ctx, json);
        AppWidgetManager mgr = AppWidgetManager.getInstance(ctx);
        int[] ids = mgr.getAppWidgetIds(new ComponentName(ctx, TradeWidget.class));
        if (ids == null || ids.length == 0) return;
        RemoteViews rv = new RemoteViews(ctx.getPackageName(), R.layout.widget_trade);

        Intent open = new Intent(ctx, MainActivity.class);
        open.setAction(Intent.ACTION_VIEW);
        open.setData(Uri.parse("divscan://open"));
        open.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK | Intent.FLAG_ACTIVITY_CLEAR_TOP);
        rv.setOnClickPendingIntent(R.id.troot, PendingIntent.getActivity(ctx, 200, open,
                PendingIntent.FLAG_UPDATE_CURRENT | PendingIntent.FLAG_IMMUTABLE));
        Intent r = new Intent(ctx, TradeWidget.class);
        r.setAction(ACT_REFRESH);
        rv.setOnClickPendingIntent(R.id.trefresh, PendingIntent.getBroadcast(ctx, 201, r,
                PendingIntent.FLAG_UPDATE_CURRENT | PendingIntent.FLAG_IMMUTABLE));

        for (int id : HOLD) rv.setTextViewText(id, "");
        rv.setTextViewText(R.id.tlast, "");
        try {
            if (json == null) throw new Exception();
            JSONObject d = new JSONObject(json);
            rv.setTextViewText(R.id.ttime, d.optString("t", ""));
            String mode = d.optString("mode", "");
            rv.setTextViewText(R.id.tmode, mode);
            rv.setTextColor(R.id.tmode, mode.startsWith("실전") ? 0xFF36D399 : mode.startsWith("정지") ? 0xFFFF5C62 : 0xFFF5C451);
            double total = d.optDouble("total", 0), pnl = d.optDouble("pnl", 0), today = d.optDouble("today", 0);
            double base = total - pnl;                         // 넣은 돈 (입금 합계)
            String pct = base > 0 ? String.format(" (%+.1f%%)", pnl / base * 100) : "";
            rv.setTextViewText(R.id.ttotal, "총자산 " + won(total, false) + "원" + pct);
            rv.setTextViewText(R.id.tsplit, "주식 " + won(d.optDouble("stock", total - d.optDouble("cash", 0)), false)
                    + " · 현금 " + won(d.optDouble("cash", 0), false) + " · " + d.optInt("n", 0) + "종목");
            rv.setTextViewText(R.id.tpnl, "손익 " + won(pnl, true) + " · 오늘 " + won(today, true));
            rv.setTextColor(R.id.tpnl, pnl > 0 ? 0xFFFF6B6B : pnl < 0 ? 0xFF6BA8FF : 0xFFC9D2DC);   // 한국식: 이익 빨강, 손실 파랑
            JSONArray h = d.optJSONArray("hold");
            if (h != null) {
                for (int i = 0; i < Math.min(h.length(), HOLD.length); i++) {
                    JSONObject x = h.getJSONObject(i);
                    double p = x.optDouble("p", 0);
                    rv.setTextViewText(HOLD[i], "· " + x.optString("n") + "  " + (p >= 0 ? "+" : "") + String.format("%.1f%%", p)
                            + (x.optBoolean("a") ? " 🔥" : ""));
                    rv.setTextColor(HOLD[i], p > 0 ? 0xFFFF8A8A : p < 0 ? 0xFF8AB8FF : 0xFFC9D2DC);
                }
                if (h.length() > HOLD.length) rv.setTextViewText(R.id.tlast, "외 " + (h.length() - HOLD.length) + "종목 · " + d.optString("last", ""));
                else rv.setTextViewText(R.id.tlast, d.optString("last", ""));
            }
        } catch (Exception e) {
            rv.setTextViewText(R.id.tmode, "");
            rv.setTextViewText(R.id.ttime, "");
            rv.setTextViewText(R.id.ttotal, RadarWidget.prefs(ctx).getString("topic", "").isEmpty()
                    ? "앱 설정에서 ntfy 주제를 넣어 주세요" : "아직 서버 상태가 없어요");
            rv.setTextViewText(R.id.tpnl, "");
            rv.setTextViewText(R.id.tsplit, "");
        }
        for (int id : ids) mgr.updateAppWidget(id, rv);
    }

    /** 잠금화면·알림창 조용한 고정 알림 (소리·진동 없음, 설정에서 끌 수 있음) */
    static void notifyLock(Context ctx, String json) {
        NotificationManager nm = (NotificationManager) ctx.getSystemService(Context.NOTIFICATION_SERVICE);
        if (nm == null) return;
        if (!RadarWidget.prefs(ctx).getBoolean("lock_notif", true) || json == null) {
            nm.cancel(77);
            return;
        }
        try {
            JSONObject d = new JSONObject(json);
            NotificationChannel ch = new NotificationChannel("trade_status", "자동매매 요약", NotificationManager.IMPORTANCE_LOW);
            ch.setShowBadge(false);
            ch.setLockscreenVisibility(Notification.VISIBILITY_PUBLIC);
            nm.createNotificationChannel(ch);
            double total = d.optDouble("total", 0), pnl = d.optDouble("pnl", 0), today = d.optDouble("today", 0);
            double base = total - pnl;
            String pct = base > 0 ? String.format(" (%+.1f%%)", pnl / base * 100) : "";
            String title = "🤖 자동매매 · " + d.optString("mode", "") + " · 손익 " + won(pnl, true) + pct;
            String line = "총자산 " + won(total, false) + " · 오늘 " + won(today, true) + " · " + d.optInt("n", 0) + "종목";
            StringBuilder big = new StringBuilder(line).append("\n주식 ").append(won(d.optDouble("stock", 0), false))
                    .append(" · 현금 ").append(won(d.optDouble("cash", 0), false));
            JSONArray h = d.optJSONArray("hold");
            if (h != null) for (int i = 0; i < h.length(); i++) {
                JSONObject x = h.getJSONObject(i);
                big.append("\n· ").append(x.optString("n")).append(String.format("  %+.1f%%", x.optDouble("p", 0)))
                        .append("  ").append(won(x.optDouble("w", 0), true)).append(x.optBoolean("a") ? " 🔥" : "");
            }
            if (!d.optString("last", "").isEmpty()) big.append("\n").append(d.optString("last"));
            big.append("\n갱신 ").append(d.optString("t", ""));
            Intent open = new Intent(ctx, MainActivity.class);
            open.setAction(Intent.ACTION_VIEW);
            open.setData(Uri.parse("divscan://open"));
            open.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK | Intent.FLAG_ACTIVITY_CLEAR_TOP);
            Notification n = new Notification.Builder(ctx, "trade_status")
                    .setSmallIcon(R.drawable.ic_stat_bot)
                    .setContentTitle(title)
                    .setContentText(line)
                    .setStyle(new Notification.BigTextStyle().bigText(big.toString()))
                    .setOngoing(true)
                    .setOnlyAlertOnce(true)
                    .setShowWhen(false)
                    .setVisibility(Notification.VISIBILITY_PUBLIC)
                    .setContentIntent(PendingIntent.getActivity(ctx, 203, open,
                            PendingIntent.FLAG_UPDATE_CURRENT | PendingIntent.FLAG_IMMUTABLE))
                    .setDeleteIntent(PendingIntent.getBroadcast(ctx, 204,
                            new Intent(ctx, TradeWidget.class).setAction(ACT_REPOST),
                            PendingIntent.FLAG_UPDATE_CURRENT | PendingIntent.FLAG_IMMUTABLE))
                    .build();
            nm.notify(77, n);
        } catch (Exception ignored) {
        }
    }
}
